"""The training-data survey: check licences, measure popularity and discover new datasets.

The registry ``resources/registry/datasets.json`` holds one entry per dataset with a human verdict ("may
weights trained on it ship in the Forge?", see ``docs/dataset-survey.md``). This module:

* ``refresh``: for every entry, reads its licence page, its Hugging Face card and its GitHub repository,
  scans the text for training restrictions, non-commercial and research-only terms, and records the
  paper's citation count (Crossref, then OpenAlex with a key, then Semantic Scholar), Hugging Face downloads and GitHub stars. It never changes a
  human verdict: when the scan suggests a different one, or a recorded licence tag changed, the entry is
  marked ``needs_review``.
* ``discover``: searches the Hugging Face Hub and GitHub for motion, mocap, rigging and animation datasets
  that the registry does not list yet, with their licence tags and popularity, for a human to review.
* ``render``: writes the tables of ``docs/dataset-survey.md`` from the registry, between markers, so the
  hand-written parts of the document stay as they are.

Command line::

    python -m text2model_forge.learn.dataset_survey all            # refresh + discover + render
    python -m text2model_forge.learn.dataset_survey refresh --only amass,100style
    python -m text2model_forge.learn.dataset_survey render          # offline

Requests carry only public dataset identifiers and a generic User-Agent. Set ``GITHUB_TOKEN``, ``OPENALEX_API_KEY`` or
``S2_API_KEY`` to raise the rate limits. The scan is a screen for a human, not a legal opinion.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import difflib
import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from ..paths import resource_root

REGISTRY = resource_root() / "registry" / "datasets.json"
DOCUMENT = resource_root().parent / "docs" / "dataset-survey.md"
USER_AGENT = "dataset-survey-script/1.0"
TABLE_START, TABLE_END = "<!-- survey:tables:start -->", "<!-- survey:tables:end -->"

VERDICT_LABELS = {
    "yes": "✅ Yes",
    "per-item": "✅ Per item",
    "research-only": "🟡 Research only",
    "paid": "💲 Paid licence",
    "ask": "❔ Unclear: ask",
    "no": "⛔ No",
}
VERDICT_ORDER = ["yes", "per-item", "paid", "ask", "research-only", "no"]
STRICTNESS = {"yes": 0, "per-item": 0, "paid": 1, "ask": 1, "research-only": 2, "no": 3}
FIT_LABELS = {"direct": "direct", "convert": "convert", "derive": "derive", "reference": "reference"}

DISCOVERY_QUERIES = ("motion capture", "mocap", "text-to-motion", "human motion", "animation dataset", "bvh",
                     "rigging", "skinning", "skeleton animation", "quadruped motion", "animal motion")
GITHUB_QUERIES = ("motion capture dataset", "text-to-motion dataset", "rigging dataset", "animal motion dataset",
                  "mocap dataset bvh")

# --------------------------------------------------------------------------- licence text screen

# "Training" only counts next to a model word: "training set", "in training" and "multi-node training" are not
# licence terms. Prohibitions are use-words ("may not be used", "prohibits"), not every "not".
_ML = (r"(?:\btrain(?:s|ing|ed)?\b(?!\s+(?:set|split|and test|data split))[^.;]{0,80}"
       r"\b(?:models?|networks?|algorithms?|methods?|systems?|A\.?I\.?)\b"
       r"|machine[- ]learning|artificial intelligence|\bA\.?I\.?\s+(?:models?|systems?|tools?|training)\b"
       r"|neural[- ]networks?|data[- ]mining|text and data mining|generative (?:AI|models?))")
_PROHIBIT = (r"(?:\bnever\b|prohibit\w*|forbid\w*|may not|must not|shall not|cannot|can't|no right"
             r"|not (?:be )?(?:used|permitted|allowed|authori[sz]ed)|restricts?\b|restricted from|\bbar(?:s|red)?\b"
             r"|without (?:the )?(?:prior |express )?(?:written )?(?:permission|consent))")
PATTERNS = {
    "noncommercial": re.compile(r"non[- ]?commercial|by-nc|\bNC\b[- ]|commercial (?:use|purposes?)[^.]{0,40}"
                                r"(?:prohibited|not (?:permitted|allowed))|cannot be used for commercial", re.I),
    "research_only": re.compile(r"(?:research|academic)(?: and educational)? (?:purposes|use) only|"
                                r"for (?:non-commercial )?(?:scientific )?research purposes|academic (?:research )?only",
                                re.I),
    "no_derivatives": re.compile(r"no[- ]?derivatives|by-nc-nd|by-nd|\bND\b 4\.0", re.I),
    "share_alike": re.compile(r"share[- ]?alike|by-sa|by-nc-sa", re.I),
    "permissive": re.compile(r"\bCC0\b|public domain|cc-by-4\.0|creativecommons\.org/licenses/by/\d|"
                             r"\bCC[- ]BY (?:3|4)\.0\b|Creative Commons Attribution(?: \d| International)|"
                             r"\bMIT License\b|Apache License|ODC-By", re.I),
}
_ML_RE = re.compile(_ML, re.I)
_PROHIBIT_RE = re.compile(_PROHIBIT, re.I)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;!?])\s+|\n{2,}|\r?\n(?=\s*[-*•\d])", text) if s.strip()]


def scan_terms(text: str) -> dict[str, list[str]]:
    """Flags found in licence or card text, each with up to two example sentences.

    ``ml_restriction``: a sentence that names training/ML/AI and a prohibition. These need a human: a
    restriction may be conditional ("for commercial use") or the opposite ("you may train").
    ``ml_mention``: ML named without a prohibition. The other flags follow ``PATTERNS``. ``permissive`` is
    dropped when a non-commercial or no-derivatives term is present (CC BY-NC contains "CC BY").
    """
    found: dict[str, list[str]] = {}

    def add(flag: str, sentence: str) -> None:
        bucket = found.setdefault(flag, [])
        if len(bucket) < 2:
            bucket.append(sentence[:220])

    for sentence in _sentences(text):
        if _ML_RE.search(sentence):
            add("ml_restriction" if _PROHIBIT_RE.search(sentence) else "ml_mention", sentence)
        for flag, pattern in PATTERNS.items():
            if pattern.search(sentence):
                add(flag, sentence)
    if "permissive" in found and ({"noncommercial", "no_derivatives"} & found.keys()):
        found.pop("permissive")
    return found


def licence_tag_hint(tag: str | None) -> str | None:
    """A verdict hint from an SPDX-style licence tag (Hugging Face or GitHub)."""
    if not tag:
        return None
    tag = tag.lower()
    if "nc" in tag.split("-") or "noncommercial" in tag:
        return "research-only"
    if tag in {"cc0-1.0", "cc0", "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "odc-by", "unlicense"} or \
            tag.startswith("cc-by-") and not ("nd" in tag.split("-")):
        return "yes"
    return "ask"


def suggest_verdict(flags: dict, tag: str | None = None) -> str:
    """The verdict the screen would give; a human decides. Restriction beats non-commercial beats permissive."""
    if "ml_restriction" in flags:
        return "no"
    if {"noncommercial", "research_only", "no_derivatives"} & flags.keys():
        return "research-only"
    hint = licence_tag_hint(tag)
    if hint:
        return hint
    return "yes" if "permissive" in flags else "ask"


def html_to_text(page: str) -> str:
    page = re.sub(r"(?is)<(script|style|noscript)\b.*?</\1>", " ", page)
    page = re.sub(r"(?i)<br\s*/?>|</(?:p|div|li|h\d|tr)>", "\n", page)
    page = re.sub(r"<[^>]+>", " ", page)
    return re.sub(r"[ \t\f\v]+", " ", html.unescape(page))


# --------------------------------------------------------------------------- network

Getter = Callable[[str, dict[str, str]], tuple[int, str]]


def http_get(url: str, headers: dict[str, str] | None = None, *, timeout: float = 30.0, retries: int = 3) -> tuple[int, str]:
    """GET with a generic User-Agent; retries 429/5xx with backoff. Returns (status, body); status 0 on failure."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                charset = response.headers.get_content_charset() or "utf-8"
                return response.status, response.read(4_000_000).decode(charset, errors="replace")
        except urllib.error.HTTPError as error:
            if error.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(60.0, 5.0 * 2 ** attempt))
                continue
            return error.code, ""
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt < retries:
                time.sleep(3.0)
                continue
            return 0, ""
    return 0, ""


def _github_headers() -> dict[str, str]:
    token = os.environ.get("GITHUB_TOKEN")
    return {"Accept": "application/vnd.github+json", **({"Authorization": f"Bearer {token}"} if token else {})}


def _s2_headers() -> dict[str, str]:
    key = os.environ.get("S2_API_KEY")
    return {"x-api-key": key} if key else {}


def _json(get: Getter, url: str, headers: dict[str, str] | None = None) -> dict | list | None:
    status, body = get(url, headers or {})
    if status != 200 or not body:
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()


def _title_matches(wanted: str, found: str) -> bool:
    return difflib.SequenceMatcher(None, _norm_title(wanted), _norm_title(found or "")).ratio() >= 0.9


def citations(get: Getter, title: str, *, pause: float = 1.2) -> int | None:
    """Citation count of the paper whose title matches ``title``, or None.

    Crossref first (no key; papers with a DOI), then OpenAlex when ``OPENALEX_API_KEY`` is set (its
    anonymous budget is shared per network and runs out), then Semantic Scholar, which rate-limits anonymous
    use hard. Only an exact-enough title match counts, so a wrong paper never lends its citations.
    """
    query = urllib.parse.urlencode({"query.bibliographic": title, "rows": 5, "select": "title,is-referenced-by-count"})
    data = _json(get, f"https://api.crossref.org/works?{query}")
    for work in ((data or {}).get("message") or {}).get("items", []) if isinstance(data, dict) else []:
        if _title_matches(title, (work.get("title") or [""])[0]):
            return int(work.get("is-referenced-by-count") or 0)
    if os.environ.get("OPENALEX_API_KEY"):
        query = urllib.parse.urlencode({"search": title, "per-page": 5, "select": "display_name,cited_by_count",
                                        "api_key": os.environ["OPENALEX_API_KEY"]})
        data = _json(get, f"https://api.openalex.org/works?{query}")
        for work in (data or {}).get("results", []) if isinstance(data, dict) else []:
            if _title_matches(title, work.get("display_name", "")):
                return int(work.get("cited_by_count") or 0)
    query = urllib.parse.urlencode({"query": title, "fields": "title,citationCount,year", "limit": 3})
    data = _json(get, f"https://api.semanticscholar.org/graph/v1/paper/search?{query}", _s2_headers())
    time.sleep(pause)
    for paper in (data or {}).get("data", []) if isinstance(data, dict) else []:
        if _title_matches(title, paper.get("title", "")):
            return int(paper.get("citationCount") or 0)
    return None


def hugging_face(get: Getter, dataset_id: str) -> dict:
    info = _json(get, f"https://huggingface.co/api/datasets/{dataset_id}") or {}
    tags = info.get("tags", []) if isinstance(info, dict) else []
    tag = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    card = (info.get("cardData") or {}) if isinstance(info, dict) else {}
    licence = card.get("license") if isinstance(card.get("license"), str) else tag
    status, readme = get(f"https://huggingface.co/datasets/{dataset_id}/raw/main/README.md", {})
    return {"downloads": info.get("downloads") if isinstance(info, dict) else None,
            "likes": info.get("likes") if isinstance(info, dict) else None,
            "gated": bool(info.get("gated")) if isinstance(info, dict) else None,
            "licence_tag": licence, "readme": readme if status == 200 else ""}


def github(get: Getter, repo: str) -> dict:
    info = _json(get, f"https://api.github.com/repos/{repo}", _github_headers()) or {}
    licence = ((info.get("license") or {}).get("spdx_id") if isinstance(info, dict) else None) or None
    status, readme = get(f"https://raw.githubusercontent.com/{repo}/HEAD/README.md", {})
    return {"stars": info.get("stargazers_count") if isinstance(info, dict) else None,
            "licence_tag": None if licence in (None, "NOASSERTION") else licence.lower(),
            "pushed": info.get("pushed_at") if isinstance(info, dict) else None,
            "readme": readme if status == 200 else ""}


# --------------------------------------------------------------------------- refresh and discover

def needs_review(recorded: str, suggested: str) -> bool:
    """A human should look when the screen finds stricter terms than recorded, or a licence we hoped for."""
    stricter = STRICTNESS[suggested] > STRICTNESS[recorded] and suggested in ("research-only", "no")
    opportunity = recorded in ("ask", "research-only") and suggested == "yes"
    return stricter or opportunity


def refresh_entry(entry: dict, get: Getter = http_get, *, today: str | None = None, with_citations: bool = True) -> dict:
    """Measure and screen one entry. Writes ``entry["auto"]`` and returns it; never edits the verdict."""
    previous = entry.get("auto") or {}
    auto: dict = {"checked": today or _dt.date.today().isoformat(), "notes": []}
    texts: list[str] = []
    tag = None
    if entry.get("hf"):
        hf = hugging_face(get, entry["hf"])
        auto["hf"] = {k: v for k, v in hf.items() if k != "readme"}
        tag = hf["licence_tag"] or tag
        texts.append(hf["readme"])
    if entry.get("github"):
        gh = github(get, entry["github"])
        auto["github"] = {k: v for k, v in gh.items() if k != "readme"}
        tag = tag or gh["licence_tag"]
        texts.append(gh["readme"])
    url = entry.get("licence_url") or ""
    if not entry.get("scan", True):
        auto["notes"].append("licence_url is a secondary source (e.g. a community list): not scanned")
    elif url.startswith("http"):
        if url.lower().endswith(".pdf"):
            auto["notes"].append("licence page is a PDF: not scanned")
        else:
            status, body = get(url, {})
            if status == 200:
                texts.append(html_to_text(body))
            else:
                auto["notes"].append(f"licence page returned {status or 'no response'}")
    if with_citations and entry.get("paper"):
        auto["citations"] = citations(get, entry["paper"])
    elif previous.get("citations") is not None:
        auto["citations"] = previous["citations"]
    flags = scan_terms("\n\n".join(t for t in texts if t))
    auto["scan"] = flags
    auto["licence_tag"] = tag
    auto["suggested"] = suggest_verdict(flags, tag)
    old_tag = previous.get("licence_tag")
    changed = bool(old_tag and tag and old_tag != tag)
    if changed:
        auto["notes"].append(f"licence tag changed: {old_tag} → {tag}")
    # A human who has read the terms acknowledges a suggestion in ``reviewed``; the same suggestion
    # does not flag again until the screen's answer or the licence tag changes.
    acknowledged = (entry.get("reviewed") or {}).get("suggested") == auto["suggested"]
    auto["needs_review"] = changed or (bool(texts) and not acknowledged
                                       and needs_review(entry["verdict"], auto["suggested"]))
    entry["auto"] = auto
    return auto


def refresh(registry: dict, get: Getter = http_get, *, only: set[str] | None = None, log=print,
            with_citations: bool = True) -> dict:
    for entry in registry["datasets"]:
        if only and entry["id"] not in only:
            continue
        auto = refresh_entry(entry, get, with_citations=with_citations)
        log(f"{entry['id']:24s} suggested {auto['suggested']:13s} recorded {entry['verdict']:13s}"
            + ("  REVIEW" if auto["needs_review"] else ""))
    registry["refreshed"] = _dt.date.today().isoformat()
    return registry


def discover(registry: dict, get: Getter = http_get, *, log=print, per_query: int = 30) -> list[dict]:
    """Datasets on the Hugging Face Hub and GitHub that the registry does not list, for human review."""
    known_hf = {e["hf"].lower() for e in registry["datasets"] if e.get("hf")}
    known_gh = {e["github"].lower() for e in registry["datasets"] if e.get("github")}
    earlier = {d["id"]: d for d in registry.get("discovered", [])}
    found: dict[str, dict] = {}
    today = _dt.date.today().isoformat()
    for query in DISCOVERY_QUERIES:
        params = urllib.parse.urlencode({"search": query, "sort": "downloads", "direction": -1, "limit": per_query})
        for item in _json(get, f"https://huggingface.co/api/datasets?{params}") or []:
            dataset_id = str(item.get("id", ""))
            if not dataset_id or dataset_id.lower() in known_hf:
                continue
            tag = next((t.split(":", 1)[1] for t in item.get("tags", []) if t.startswith("license:")), None)
            key = f"hf:{dataset_id}"
            found.setdefault(key, {"id": key, "source": "huggingface", "name": dataset_id,
                                   "url": f"https://huggingface.co/datasets/{dataset_id}", "licence_tag": tag,
                                   "hint": licence_tag_hint(tag) or "ask", "downloads": item.get("downloads"),
                                   "likes": item.get("likes"), "query": query})
    for query in GITHUB_QUERIES:
        params = urllib.parse.urlencode({"q": f"{query} in:name,description", "sort": "stars", "order": "desc",
                                         "per_page": min(per_query, 30)})
        data = _json(get, f"https://api.github.com/search/repositories?{params}", _github_headers()) or {}
        for item in data.get("items", []) if isinstance(data, dict) else []:
            repo = str(item.get("full_name", ""))
            if not repo or repo.lower() in known_gh:
                continue
            spdx = ((item.get("license") or {}).get("spdx_id") or "")
            tag = None if spdx in ("", "NOASSERTION") else spdx.lower()
            key = f"gh:{repo}"
            found.setdefault(key, {"id": key, "source": "github", "name": repo, "url": item.get("html_url"),
                                   "licence_tag": tag, "hint": licence_tag_hint(tag) or "ask",
                                   "stars": item.get("stargazers_count"),
                                   "description": (item.get("description") or "")[:160], "query": query})
        time.sleep(7.0)  # GitHub search allows 10 unauthenticated requests a minute
    for key, item in found.items():
        item["first_seen"] = earlier.get(key, {}).get("first_seen", today)
        item["reviewed"] = earlier.get(key, {}).get("reviewed", False)
    registry["discovered"] = sorted(found.values(), key=lambda d: -(d.get("downloads") or d.get("stars") or 0))
    log(f"discovered {len(found)} unlisted datasets/repositories")
    return registry["discovered"]


# --------------------------------------------------------------------------- render

def _short(number: int | None) -> str:
    if number is None:
        return ""
    return f"{number / 1000:.1f}k" if number >= 1000 else str(number)


def popularity(entry: dict) -> str:
    auto = entry.get("auto") or {}
    parts = []
    if auto.get("citations") is not None:
        parts.append(f"{_short(auto['citations'])} cites")
    if (auto.get("hf") or {}).get("downloads") is not None:
        parts.append(f"{_short(auto['hf']['downloads'])} HF dl/mo")
    if (auto.get("github") or {}).get("stars") is not None:
        parts.append(f"★{_short(auto['github']['stars'])}")
    return ", ".join(parts) or "—"


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_tables(registry: dict) -> str:
    rows = registry["datasets"]
    counts = {v: sum(r["verdict"] == v for r in rows) for v in VERDICT_ORDER}
    lines = [f"*{len(rows)} datasets; " + ", ".join(f"{VERDICT_LABELS[v]} {counts[v]}" for v in VERDICT_ORDER)
             + f". Registry updated {registry.get('updated', '?')}"
             + (f", refreshed {registry['refreshed']}" if registry.get("refreshed") else "") + ".*", ""]
    groups = registry.get("groups") or list(dict.fromkeys(r["group"] for r in rows))
    for group in groups:
        members = sorted((r for r in rows if r["group"] == group),
                         key=lambda r: (VERDICT_ORDER.index(r["verdict"]), r["name"].lower()))
        if not members:
            continue
        lines += [f"### {group}", "",
                  "| Dataset | Data | Size | Known | For | Fit | Licence | Train & ship in the Forge? | Why |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in members:
            name = f"[{r['name']}]({r['licence_url']})" if r.get("licence_url") else r["name"]
            review = " ⚠ review" if (r.get("auto") or {}).get("needs_review") else ""
            lines.append("| " + " | ".join(_cell(x) for x in (
                name, r["data"], r["size"], popularity(r), ", ".join(r.get("for") or []) or "—",
                FIT_LABELS[r["fit"]], r["licence"], VERDICT_LABELS[r["verdict"]] + review, r["why"])) + " |")
        lines.append("")
    discovered = [d for d in registry.get("discovered", []) if not d.get("reviewed")]
    if discovered:
        lines += ["### Found by the script, not reviewed yet", "",
                  f"*Top {min(40, len(discovered))} of {len(discovered)} by downloads or stars. The licence tag is "
                  "what the host reports; read the terms before adding a row above.*", "",
                  "| Name | Host | Licence tag | Screen hint | Popularity | First seen |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for d in discovered[:40]:
            pop = f"{_short(d.get('downloads'))} dl" if d.get("downloads") is not None else f"★{_short(d.get('stars'))}"
            lines.append("| " + " | ".join(_cell(x) for x in (
                f"[{d['name']}]({d['url']})", d["source"], d.get("licence_tag") or "none",
                VERDICT_LABELS.get(d.get("hint", "ask"), d.get("hint")), pop, d.get("first_seen", ""))) + " |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render(registry: dict, document: Path = DOCUMENT) -> None:
    text = document.read_text(encoding="utf-8")
    start, end = text.index(TABLE_START) + len(TABLE_START), text.index(TABLE_END)
    document.write_text(text[:start] + "\n\n" + render_tables(registry) + "\n" + text[end:], encoding="utf-8")


def load(path: Path = REGISTRY) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save(registry: dict, path: Path = REGISTRY) -> None:
    path.write_text(json.dumps(registry, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m text2model_forge.learn.dataset_survey",
                                     description="Training-data survey: licences, popularity, discovery.")
    parser.add_argument("command", choices=("refresh", "discover", "render", "all"))
    parser.add_argument("--only", help="comma-separated registry ids (refresh)")
    parser.add_argument("--no-citations", action="store_true", help="skip Semantic Scholar (refresh)")
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--document", type=Path, default=DOCUMENT)
    args = parser.parse_args(argv)
    registry = load(args.registry)
    if args.command in ("refresh", "all"):
        refresh(registry, only=set(args.only.split(",")) if args.only else None, with_citations=not args.no_citations)
        save(registry, args.registry)
    if args.command in ("discover", "all"):
        discover(registry)
        save(registry, args.registry)
    if args.command in ("render", "all", "refresh", "discover"):
        render(registry, args.document)
    review = [e["id"] for e in registry["datasets"] if (e.get("auto") or {}).get("needs_review")]
    if review:
        print(f"{len(review)} entries need a human look: {', '.join(review)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
