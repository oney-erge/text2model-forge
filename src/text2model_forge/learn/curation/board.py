"""Owner review boards (``docs/data-curation-plan.md`` section 6): one static page, no server.

Each card shows a GIF or image, a title and text, optional hidden details, and the owner's controls:
Useful / Not useful / Unsure, a reason for "Not useful" (``bad_motion``, ``wrong_label``, ``style``,
``other``: only ``bad_motion`` becomes a preference row, 9.5) and a comment. Choices persist in the
browser's local storage; "Export decisions" gives the JSON to save as ``review/decisions.json``.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

REASONS = ("bad_motion", "wrong_label", "style", "other")

_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>
body{{font:14px system-ui,sans-serif;margin:16px;background:#f6f6f6}} h1{{font-size:18px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:12px}}
.card{{background:#fff;border-radius:8px;padding:10px;box-shadow:0 1px 3px #0002}} .card img{{width:100%;border-radius:4px}}
.card h3{{font-size:14px;margin:6px 0}} .text{{color:#333}} details{{color:#666;font-size:12px;margin-top:6px}}
.ctl label{{margin-right:8px}} .done{{outline:3px solid #2a2}} .bad{{outline:3px solid #c33}} .unsure{{outline:3px solid #ca2}}
textarea{{width:100%}} #export{{position:sticky;top:0;background:#f6f6f6;padding:6px 0;z-index:2}}</style></head><body>
<h1>{title}</h1><p>{intro}</p><div id="export"><button onclick="exp()">Export decisions</button> <span id="count"></span>
<textarea id="out" rows="4" style="display:none"></textarea></div><div class="grid">{cards}</div><script>
const KEY={key};const S=JSON.parse(localStorage.getItem(KEY)||"{{}}");
function save(){{localStorage.setItem(KEY,JSON.stringify(S));paint();}}
function set(id,f,v){{S[id]=S[id]||{{}};S[id][f]=v;save();}}
function paint(){{let n=0;document.querySelectorAll('.card').forEach(c=>{{const d=S[c.dataset.id]||{{}};
c.className='card'+(d.decision=='useful'?' done':d.decision=='not_useful'?' bad':d.decision=='unsure'?' unsure':'');
if(d.decision)n++;c.querySelectorAll('input[type=radio]').forEach(r=>r.checked=(d.decision==r.value));
const s=c.querySelector('select');s.value=d.reason||'';s.disabled=d.decision!='not_useful';
c.querySelector('textarea').value=d.comment||'';}});document.getElementById('count').textContent=n+' / '+
document.querySelectorAll('.card').length+' decided';}}
function exp(){{const o=document.getElementById('out');o.style.display='block';o.value=JSON.stringify({{board:KEY,decisions:S}},null,1);o.select();}}
paint();</script></body></html>"""

_CARD = """<div class="card" data-id="{id}"><img src="{media}" alt="{title}" loading="lazy"><h3>{title}</h3>
<div class="text">{text}</div><div class="ctl">
<label><input type="radio" name="d{n}" value="useful" onchange="set('{id}','decision',this.value)"> Useful</label>
<label><input type="radio" name="d{n}" value="not_useful" onchange="set('{id}','decision',this.value)"> Not useful</label>
<label><input type="radio" name="d{n}" value="unsure" onchange="set('{id}','decision',this.value)"> Unsure</label>
<select onchange="set('{id}','reason',this.value)"><option value="">reason…</option>{reasons}</select></div>
<textarea rows="1" placeholder="comment" onchange="set('{id}','comment',this.value)"></textarea>{details}</div>"""


def write_board(folder: Path | str, cards: list[dict], *, title: str, intro: str = "", key: str | None = None) -> Path:
    """Write ``index.html`` in ``folder``. A card: ``id``, ``media`` (path relative to the folder), ``title``,
    ``text``, optional ``details`` (shown folded). Card order is kept, so shuffle before calling for a blind board."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    reasons = "".join(f'<option value="{r}">{r.replace("_", " ")}</option>' for r in REASONS)
    body = []
    for n, card in enumerate(cards):
        details = card.get("details")
        body.append(_CARD.format(id=html.escape(str(card["id"]), quote=True), media=html.escape(str(card["media"]), quote=True),
                                 title=html.escape(str(card.get("title", ""))), text=html.escape(str(card.get("text", ""))),
                                 n=n, reasons=reasons,
                                 details=f"<details><summary>details</summary><pre>{html.escape(details)}</pre></details>"
                                 if details else ""))
    page = _PAGE.format(title=html.escape(title), intro=html.escape(intro), cards="\n".join(body),
                        key=json.dumps(key or f"board:{folder.name}"))
    path = folder / "index.html"
    path.write_text(page, encoding="utf-8")
    (folder / "cards.json").write_text(json.dumps(cards, indent=1), encoding="utf-8")
    return path
