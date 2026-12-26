"""T2 that predicts the clean motion instead of the flow's velocity (interim check, 21 December): the loss, the sampler,
the time draw, the acceleration term, and that the setting is kept with the run (needs torch; CPU only)."""
from __future__ import annotations

import json

import pytest
from motion_v2_support import spider, write_cache
from test_motion_t2_v2 import B, awake, make_batch

torch = pytest.importorskip("torch")

from forge_motion.data import compute_stats  # noqa: E402
from forge_motion.model import FlowT2  # noqa: E402
from forge_motion.portable import MODEL_FIELDS  # noqa: E402
from forge_motion.train import load_generator, train  # noqa: E402


def model_of(predicts: str) -> FlowT2:
    torch.manual_seed(0)
    return awake(FlowT2(dim=32, depth=2, heads=2, v2=True, predicts=predicts))


def answering(model: FlowT2, answer, seen: list | None = None) -> FlowT2:
    """The same model with its network replaced by ``answer(x, t)``; ``seen`` collects the flow times it was asked at."""
    def net(x, t, **_):
        if seen is not None:
            seen.append(t.clone())
        return answer(x, t)
    model.net.forward = net
    return model


def test_the_default_is_the_velocity_loss_on_a_plain_bell_curve_as_before() -> None:
    model, batch = model_of("velocity"), make_batch()
    torch.manual_seed(5)
    got = model.loss(batch)
    torch.manual_seed(5)
    x1 = batch["x"]
    x0 = torch.randn_like(x1)
    uniform = torch.rand(B)
    t = torch.sigmoid(torch.randn_like(uniform))
    xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
    extra = {k: batch[k] for k in FlowT2.V2_INPUTS if k in batch}
    out = model.net(xt, t, skeleton=batch["skeleton"], names=batch["names"], graph=batch["graph"], joint_mask=batch["joint_mask"],
                    frame_mask=batch["frame_mask"], text=batch["text"], has_text=batch["has_text"], known=batch["known"],
                    known_x=x1, **extra)
    assert float(got) == pytest.approx(float((out - (x1 - x0)).square().mean()), rel=1e-5)
    assert FlowT2(dim=32, depth=1, heads=2).predicts == "velocity"
    with pytest.raises(ValueError, match="predicts"):
        FlowT2(dim=32, depth=1, heads=2, predicts="noise")


def test_a_clean_model_that_answers_the_real_motion_has_no_loss_at_any_time_and_a_velocity_model_does() -> None:
    batch = make_batch()
    for mean in (-4.0, 0.0, 6.0):                     # near noise, in the middle, and past the floor near the data
        clean = answering(model_of("clean"), lambda x, t: batch["x"])
        assert float(clean.loss(batch, time_mean=mean, time_sd=0.1)) == pytest.approx(0.0, abs=1e-9)
    velocity = answering(model_of("velocity"), lambda x, t: batch["x"])
    assert float(velocity.loss(batch)) > 0.1
    # Wrong by the same amount, a clean answer costs more the less time is left, and no more than the floor allows.
    off = answering(model_of("clean"), lambda x, t: batch["x"] + 0.1)
    early, late, last = (float(off.loss(batch, time_mean=m, time_sd=1e-3)) for m in (-4.0, 2.0, 9.0))
    assert early < late < last == pytest.approx((0.1 / FlowT2.CLEAN_FLOOR) ** 2, rel=1e-3)


def test_the_velocity_of_a_clean_answer_is_the_way_to_it_over_the_time_left() -> None:
    model = model_of("clean")
    xt, answer, t = torch.zeros(B, 3, 2, 12), torch.ones(B, 3, 2, 12), torch.tensor([0.5, 0.99])
    got = model.velocity(answer, xt, t, 0.05)
    assert got[0].unique().tolist() == pytest.approx([2.0]) and got[1].unique().tolist() == pytest.approx([20.0])
    assert model_of("velocity").velocity(answer, xt, t, 0.05) is answer


@pytest.mark.parametrize("cfg", [1.0, 3.0])
def test_sampling_a_clean_model_ends_on_its_own_answer(cfg) -> None:
    batch = make_batch()
    target = torch.linspace(-1, 1, batch["x"].numel()).reshape(batch["x"].shape)
    clean = answering(model_of("clean"), lambda x, t: target)
    out = clean.sample({k: v for k, v in batch.items() if k not in ("x", "known")}, steps=5, cfg=cfg,
                       generator=torch.Generator().manual_seed(1))
    assert torch.allclose(out, target, atol=1e-5)
    velocity = answering(model_of("velocity"), lambda x, t: target)          # the same answer read as a velocity: noise + it
    noise = torch.randn(batch["x"].shape, generator=torch.Generator().manual_seed(1))
    moved = velocity.sample({k: v for k, v in batch.items() if k not in ("x", "known")}, steps=5, cfg=cfg, noise=noise)
    assert torch.allclose(moved, noise + target, atol=1e-5)


def test_the_usual_sampler_takes_28_passes_its_first_steps_are_the_small_ones_and_it_ends_where_forty_do() -> None:
    batch = {k: v for k, v in make_batch().items() if k not in ("x", "known")}
    model = model_of("velocity")
    told = []
    model.net.forward = lambda x, t, has_text, **_: told.append((float(t[0]), bool(has_text[0]))) or torch.full_like(x, 1.0)
    out = model.sample(batch, cfg=3.0, noise=torch.zeros(make_batch()["x"].shape))
    assert out.unique().tolist() == pytest.approx([1.0])                     # the steps add up to the whole way
    times = [t for t, right in told if right]
    gaps = [b - a for a, b in zip([*times], [*times[1:], 1.0])]
    assert len(times) == 16 and gaps == sorted(gaps) and gaps[0] < 1 / 40 < gaps[-1]
    assert len(told) == 28 and max(t for t, right in told if not right) < 0.5


def test_the_early_guidance_acts_on_the_first_fifth_alone_and_none_is_the_guidance_as_before() -> None:
    batch = {k: v for k, v in make_batch().items() if k not in ("x", "known")}
    model = model_of("velocity")
    told = []
    model.net.forward = lambda x, t, has_text, **_: told.append(float(t[0])) or torch.full_like(x, 1.0) * has_text[:, None, None, None]
    noise = torch.zeros(make_batch()["x"].shape)
    # With a sentence the velocity is 1, without it 0: guidance g moves by g / steps a step.
    assert model.sample(batch, steps=10, shift=1.0, guided_until=1.0, cfg=3.0, noise=noise).unique().tolist() == pytest.approx([3.0])
    assert model.sample(batch, steps=10, shift=1.0, guided_until=1.0, cfg=3.0, early_cfg=8.0, noise=noise).unique().tolist() == pytest.approx([2 * 0.8 + 8 * 0.3])
    told.clear()
    assert model.sample(batch, steps=10, shift=1.0, guided_until=1.0, cfg=1.0, early_cfg=8.0, noise=noise).unique().tolist() == pytest.approx([2 * 0.8 + 8 * 0.1])
    assert len(told) == 2 * 2 + 8                                            # one pass a step where there is no guidance


def test_the_acceleration_term_sees_shake_that_a_frame_by_frame_error_cannot() -> None:
    frames = torch.arange(8, dtype=torch.float32)[None, :, None, None]
    real = (0.1 * frames).expand(1, 8, 3, 12)
    weight = torch.ones(1, 8, 3, 1)
    shifted = real + 0.05                                                    # wrong everywhere by the same amount: no shake
    shaking = real + 0.05 * torch.where(frames.long() % 2 == 0, 1.0, -1.0)   # the same error a frame, alternating
    assert float((shifted - real).square().mean()) == pytest.approx(float((shaking - real).square().mean()))
    assert float(FlowT2.acceleration_loss(real, shifted, weight)) == pytest.approx(0.0, abs=1e-10)
    assert float(FlowT2.acceleration_loss(real, shaking, weight)) == pytest.approx((4 * 0.05) ** 2, rel=1e-4)
    padded = weight.clone()
    padded[:, 5:] = 0                                                        # frames past the clip's end do not count
    assert float(FlowT2.acceleration_loss(real, torch.cat([real[:, :5], shaking[:, 5:]], 1), padded)) == pytest.approx(0.0, abs=1e-10)


def test_the_flow_time_is_drawn_where_the_bell_curve_is_placed() -> None:
    batch, seen = make_batch(), []
    model = answering(model_of("clean"), lambda x, t: batch["x"], seen)
    torch.manual_seed(0)
    model.loss(batch, time_mean=-3.0, time_sd=0.2)
    model.loss(batch, time_mean=3.0, time_sd=0.2)
    model.loss(batch, time_mean=3.0, time_sd=0.2, uniform_timestep_fraction=1.0)       # all even: the bell curve is not used
    assert float(seen[0].max()) < 0.12 and float(seen[1].min()) > 0.88
    torch.manual_seed(0)
    again = []
    answering(model, lambda x, t: batch["x"], again).loss(batch, uniform_timestep_fraction=1.0)
    torch.manual_seed(0)
    torch.randn_like(batch["x"])
    assert torch.equal(again[0], torch.rand(B))


def test_a_run_keeps_what_it_predicts_and_will_not_resume_as_the_other_kind(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    clips = ([{"split": "train", "family": "quadruped", "caption": "a quadruped trots"} for _ in range(6)]
             + [{"split": "val", "family": "quadruped", "caption": "a quadruped trots"}])
    cache = write_cache(tmp_path / "cache", parents=spider(legs=4, segments=2, toes=0), clips=clips)
    monkeypatch.setattr("forge_motion.data.MIN_FAMILY_WINDOWS", 5)
    compute_stats(cache, family_root=True)
    options = dict(steps=2, batch_size=2, lr=1e-3, save_every=2, resume=False, dim=32, depth=1, heads=2, device="cpu",
                   log_every=1, eval_every=2, max_tokens=None, warmup_steps=1, v2=True, min_disk_gib=0.0,
                   predicts="clean", time_mean=-0.8, time_sd=0.8, acceleration_loss_weight=1.0, uniform_timestep_fraction=0.1)
    run = tmp_path / "run"
    asked, loss = [], FlowT2.loss
    monkeypatch.setattr(FlowT2, "loss", lambda self, batch, **kw: asked.append({**kw, "model": self.predicts}) or loss(self, batch, **kw))
    assert train("t2", cache, run, **options)["steps"] == 2
    trained = [kw for kw in asked if "contact_loss_weight" in kw]            # the training steps (validation asks less)
    assert trained and all(kw["time_mean"] == -0.8 and kw["time_sd"] == 0.8 and kw["acceleration_loss_weight"] == 1.0
                           for kw in trained)
    assert {kw["model"] for kw in asked} == {"clean"}                        # the trained model and its averaged copy
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    assert meta["predicts"] == "clean" and meta["training"]["time_mean"] == -0.8 and meta["training"]["time_sd"] == 0.8
    assert meta["training"]["acceleration_loss_weight"] == 1.0
    model, _, _, _ = load_generator(run, device="cpu")
    assert model.predicts == "clean" and "predicts" in MODEL_FIELDS          # the stand-alone bundle carries it too
    for change in ({"predicts": "velocity"}, {"time_mean": 0.0}, {"acceleration_loss_weight": 0.0}):
        with pytest.raises(ValueError, match="prediction target"):
            train("t2", cache, run, **{**options, "resume": True, "steps": 4, **change})
    plain = tmp_path / "plain"
    train("t2", cache, plain, **{**options, "predicts": "velocity"})
    assert load_generator(plain, device="cpu")[0].predicts == "velocity"
    old = json.loads((plain / "meta.json").read_text(encoding="utf-8"))
    old.pop("predicts")                                                      # a run from before this setting existed
    (plain / "meta.json").write_text(json.dumps(old), encoding="utf-8")
    assert load_generator(plain, device="cpu")[0].predicts == "velocity"
