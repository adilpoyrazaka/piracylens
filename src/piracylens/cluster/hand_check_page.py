"""The page on which a person labels the pairs of the hand check.

One HTML file without any outside resource. Page addresses are untrusted text: they are escaped
here and never become a link. The page keeps unfinished labels in the browser if it allows
that, and saves a labels file once every pair has a label.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
from collections.abc import Mapping, Sequence

_STYLE = """
:root { color-scheme: light dark; }
body { font: 16px/1.5 system-ui, sans-serif; margin: 0 auto; max-width: 1300px;
  padding: 1rem 1rem 6rem; }
section { border-top: 1px solid #8888; padding: 1rem 0; }
.lists { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; }
ol { font: 14px/1.5 ui-monospace, monospace; margin: 0; padding-left: 2.2rem;
  overflow-wrap: anywhere; }
fieldset { border: 0; margin: 1rem 0 0; padding: 0; }
label { display: inline-block; padding: .4rem 1.2rem .4rem 0; cursor: pointer; }
footer { position: fixed; inset: auto 0 0; padding: .7rem 1rem; background: Canvas;
  border-top: 1px solid #8888; display: flex; gap: 1rem; align-items: center; }
button { font: inherit; padding: .3rem 1rem; }
"""

_SCRIPT = """
const pairsHash = document.body.dataset.pairs, total = Number(document.body.dataset.total);
const store = "hand-check-" + pairsHash;
const form = document.querySelector("form"), count = document.querySelector("#count");
const save = document.querySelector("#save"), next = document.querySelector("#next");
const read = () => Object.fromEntries(new FormData(form));
function update() {
  const done = Object.keys(read()).length;
  count.textContent = done + " of " + total + " labelled";
  save.disabled = done < total;
  next.disabled = done === total;
}
try {
  const old = JSON.parse(localStorage.getItem(store) || "{}");
  for (const [pair, label] of Object.entries(old)) {
    const box = form.querySelector(`input[name="${pair}"][value="${label}"]`);
    if (box) box.checked = true;
  }
} catch (error) { /* The browser keeps nothing; the page still works. */ }
form.addEventListener("change", () => {
  try { localStorage.setItem(store, JSON.stringify(read())); } catch (error) { /* As above. */ }
  update();
});
next.addEventListener("click", () => {
  const open = [...document.querySelectorAll("section")].find(s => !s.querySelector(":checked"));
  if (open) open.scrollIntoView({ behavior: "smooth" });
});
save.addEventListener("click", () => {
  const data = { pairs_sha256: pairsHash, labeller: "person", labels: read() };
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1) + "\\n"]));
  link.download = "hand_check_labels_person.json";
  link.click();
});
update();
"""


def _source(text: str) -> str:
    return "'sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode() + "'"


def make_page(
    pairs: Sequence[Mapping[str, Sequence[str]]], pairs_sha256: str, meaning: Mapping[str, str]
) -> str:
    """The page for these pairs; each pair holds the shown addresses of its two sites."""
    policy = f"default-src 'none'; style-src {_source(_STYLE)}; script-src {_source(_SCRIPT)}"
    parts = []
    for number, pair in enumerate(pairs, 1):
        lists = "".join(
            f"<div><h3>Site {side.upper()}</h3><ol>"
            + "".join(f"<li>{html.escape(address)}</li>" for address in pair[side])
            + "</ol></div>"
            for side in ("a", "b")
        )
        boxes = "".join(
            f'<label><input type="radio" name="{number}" value="{label}"> '
            f"{label.replace('_', ' ')}</label>"
            for label in meaning
        )
        parts.append(
            f'<section><h2>Pair {number}</h2><div class="lists">{lists}</div>'
            f"<fieldset>{boxes}</fieldset></section>"
        )
    guide = "".join(
        f"<li><b>{label.replace('_', ' ')}</b>: {html.escape(text)}</li>"
        for label, text in meaning.items()
    )
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
        f"<title>Hand check</title><style>{_STYLE}</style></head>"
        f'<body data-pairs="{html.escape(pairs_sha256)}" data-total="{len(pairs)}">'
        "<h1>Do these two lists of page addresses belong together?</h1>"
        f"<ul>{guide}</ul><p>Judge every pair on its own. Do not aim for any share of labels. "
        "<code>[site]</code> stands for a hidden site name.</p>"
        f'<form autocomplete="off">{"".join(parts)}</form>'
        '<footer><span id="count" aria-live="polite"></span>'
        '<button type="button" id="next">Next open pair</button>'
        '<button type="button" id="save">Save labels</button></footer>'
        f"<script>{_SCRIPT}</script></body></html>\n"
    )


def page_json(pairs: Sequence[Mapping[str, Sequence[str]]]) -> str:
    """The same pairs as data, for a labeller who reads text; its hash names the set of pairs."""
    return json.dumps({"pairs": list(pairs)}, ensure_ascii=False, indent=1) + "\n"
