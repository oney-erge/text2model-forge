"""An isolated CPU planner produces drafts and never becomes a build step."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from text2model_forge.asset_language import cli, cpu_planner as cpu
from text2model_forge.asset_language.performance import describe_performance, propose_performance


REQUEST = "Walk 4 steps in 1.6 seconds, turn right 60 degrees in 6 steps over 2.4 seconds, strike"
SCORE = """performance 1
grip
walk entry 1.6 steps 4
turn side 2.4 -60 steps 6
strike hit 1.35
release
"""


def _propose(request, score):
    def respond(**options):
        for demo in options["messages"]:
            if demo["role"] == "assistant":
                example = json.loads(demo["content"])
                if example["score"]:
                    describe_performance(example["score"])
        return options["response_model"](score=score, unresolved="")

    return propose_performance(request, lambda: (SimpleNamespace(request=respond), "local"))


def test_proposal_checks_explicit_instructions_separately_from_draft_syntax():
    assert _propose(REQUEST, SCORE)["request_check"] == "matched"
    assert _propose("Approach, pivot and attack.", SCORE)["request_check"] == "needs_review"
    assert _propose(SCORE, SCORE)["request_check"] == "matched"
    for change in (("-60", "60"), ("2.4", "2.8"), ("steps 4", "steps 5"),
                   ("strike hit 1.35\n", ""), ("grip\n", "prefer authored 1\ngrip\n")):
        altered = SCORE.replace(*change)
        describe_performance(altered)
        with pytest.raises(ValueError, match="changed the requested motion"):
            _propose(REQUEST, altered)


@pytest.mark.parametrize("quantity", ["2.4 seconds", "6 steps", "60 degrees"])
def test_free_form_prose_gets_one_correction_for_missing_quantities(quantity):
    attempts = []
    request = "A quick pivot over " + quantity + ". Strike once."

    def respond(**options):
        attempts.append(options["messages"][-1]["content"])
        text = SCORE if len(attempts) == 2 else SCORE.replace("2.4 -60 steps 6", "2 -40 steps 5")
        return options["response_model"](score=text, unresolved="")

    result = propose_performance(request, lambda: (SimpleNamespace(request=respond), "local"))
    assert attempts[0] == request and len(attempts) == 2 and quantity in attempts[1]
    assert result["request_check"] == "needs_review"
    with pytest.raises(ValueError, match="omitted " + quantity):
        _propose(request, SCORE.replace("2.4 -60 steps 6", "2 -40 steps 5"))


def test_numbers_on_the_wrong_phase_or_heading_do_not_satisfy_the_request():
    request = "Pivot right 60 degrees over 2.4 seconds."
    wrong_time = SCORE.replace("entry 1.6", "entry 2.4").replace("side 2.4", "side 1.6")
    with pytest.raises(ValueError, match="omitted 2.4 seconds"):
        _propose(request, wrong_time)
    with pytest.raises(ValueError, match="omitted 60 degrees"):
        _propose(request, SCORE.replace("-60", "60"))
    assert _propose(request, SCORE)["request_check"] == "needs_review"


def _args(tmp_path, *options):
    source = tmp_path / "request.txt"
    source.write_text(REQUEST)
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers())
    return parser.parse_args(["program", "perform", str(source), *options])


@pytest.mark.parametrize("options", [
    ("--llama-server", "path"),
    ("--cpu-gguf", "path"),
    ("--cpu-gguf", "path", "--propose"),
    ("--cpu-gguf", "path", "--propose", "--check", "--out", "ignore"),
    ("--cpu-gguf", "path", "--propose", "--check", "--prepare", "ignore"),
])
def test_cli_rejects_cpu_options_outside_draft_mode(tmp_path, options, monkeypatch):
    monkeypatch.setattr(cli, "_model", lambda: pytest.fail("called the configured model"))
    monkeypatch.setattr(cpu, "propose_cpu", lambda *a: pytest.fail("started a worker"))
    with pytest.raises(ValueError):
        cli._run(_args(tmp_path, *options))


@pytest.mark.parametrize("failure", ["", "wrong-server", "worker-exit", "wrong-turn"])
def test_cpu_cli_process_scope_and_isolation(tmp_path, monkeypatch, failure):
    gguf = tmp_path / "weights.gguf"
    gguf.write_bytes(b"GGUF")
    executable = tmp_path / "llama-server"
    monkeypatch.setenv("LLAMA_ARG_HOST", "0.0.0.0")
    monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS", "99")
    monkeypatch.setattr(cpu.shutil, "which", lambda path: path)
    monkeypatch.setattr(cli, "_model", lambda: pytest.fail("called configured endpoint"))
    state = {}

    class Worker:
        def __init__(self, command, env, **kwargs):
            assert Path(command[0]) == executable
            assert "--offline" in command and "--no-op-offload" in command
            assert not any(k.startswith("LLAMA_ARG_") for k in env)
            assert env["CUDA_VISIBLE_DEVICES"] == "-1"
            assert env["LLAMA_API_KEY"] == state["key"]
            for option, value in (("--device", "none"), ("--host", "127.0.0.1"),
                                  ("--gpu-layers", "0"), ("--model", str(gguf))):
                assert command[command.index(option)+1] == value
            state["alias"] = command[command.index("--alias")+1]
            state["alive"] = failure != "worker-exit"

        def poll(self):
            return None if state["alive"] else 1

        def terminate(self):
            state["alive"] = False

        def wait(self, timeout):
            assert not state["alive"]

    class Loopback:
        def __init__(self, base_url, headers, trust_env, follow_redirects, **kwargs):
            assert base_url.startswith("http://127.0.0.1:")
            assert not trust_env and not follow_redirects
            state["key"] = headers["Authorization"].split()[1]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url, timeout):
            assert url == "/v1/models"
            alias = "unrelated" if failure == "wrong-server" else state["alias"]
            return SimpleNamespace(status_code=200, json=lambda: {"data": [{"id": alias}]})

        def post(self, url, **params):
            state["sent"] = True
            assert url == "/v1/chat/completions"
            assert params["json"]["model"] == state["alias"]
            score = SCORE.replace("-60", "60") if failure == "wrong-turn" else SCORE
            msg = {"content": json.dumps({"score": score, "unresolved": ""})}
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"choices":[{"message":msg}]})

    monkeypatch.setattr(cpu.subprocess, "Popen", Worker)
    monkeypatch.setattr(cpu.httpx, "Client", Loopback)
    args = _args(tmp_path, "--check", "--propose", "--cpu-gguf", str(gguf), "--llama-server", str(executable))
    if failure:
        with pytest.raises(ValueError):
            cli._run(args)
    else:
        result = cli._run(args)
        assert result["model"] == "weights.gguf" and result["status"] == "draft"
    assert bool(state.get("sent")) == (failure in {"", "wrong-turn"})
    assert not state["alive"]
