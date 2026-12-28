"""Hand check of the truth: does the address rule agree with two labellers who read them?

`draw` picks pairs that the rule calls the same origin and pairs it calls different, shuffles
them and writes a page and a data file with the page addresses only. The answers of the rule go
to a separate file; only its hash is printed. `compare` reads the finished labels of both
labellers and reports how often the rule agrees with each. It changes neither the rule nor the
result of the clustering.

Usage (from the repo root; needs the reading of the truth):
    python -m piracylens.cluster.hand_check draw
    python -m piracylens.cluster.hand_check compare --person FILE --ai-model FILE
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import unquote

import duckdb
import numpy as np
from statsmodels.stats.proportion import proportion_confint

from piracylens.cluster.hand_check_page import make_page, page_json
from piracylens.cluster.hand_check_rules import (
    LABELS,
    RULES,
    HandCheckRules,
    RulesError,
    load_rules,
)
from piracylens.cluster.preregistration import DEFAULT_PATH, Preregistration
from piracylens.cluster.reading import BASELINE, load_labels
from piracylens.cluster.tables import SiteTables, TablesError, load_tables, sha256
from piracylens.cluster.truth import ALONE, Truth, make_truth, read_addresses, usable_addresses

DEFAULT_FOLDER = Path("data/interim/cluster")
OUT = "hand_check"
SITE = "[site]"


def draw_pairs(
    truth: Truth, clusterings: Sequence[np.ndarray], same: int, different: int, seed: int
) -> list[tuple[int, int, str]]:
    """Shuffled pairs of positions in the truth with the answer of the rule.

    `clusterings` hold a label per judged site; only sites that one of them joins can become a
    pair of different sites.
    """
    rng = np.random.default_rng(seed)
    n = len(truth.sites)
    used = np.zeros(int(truth.family.max()) + 1, dtype=bool)

    def relatives(site: int) -> np.ndarray:
        return np.concatenate(
            [truth.second[truth.first == site], truth.first[truth.second == site]]
        )

    def strangers(site: int) -> np.ndarray:
        joined = np.zeros(n, dtype=bool)
        for labels in clusterings:
            if labels[site] != ALONE:
                joined |= labels == labels[site]
        joined[site] = False
        mates = np.flatnonzero(joined)
        shared = truth.addresses[mates] @ truth.addresses[[site]].T
        return mates[shared.toarray().ravel() == 0]

    pairs = []
    for answer, wanted, partners in (
        ("same", same, relatives),
        ("different", different, strangers),
    ):
        found = 0
        for site in rng.permutation(n):
            if found == wanted:
                break
            if used[truth.family[site]]:
                continue
            free = partners(site)
            free = np.sort(free[~used[truth.family[free]]])
            if not len(free):
                continue
            partner = rng.choice(free)
            used[truth.family[[site, partner]]] = True
            pairs.append((int(site), int(partner), answer))
            found += 1
        if found < wanted:
            raise TablesError(f"only {found} of {wanted} pairs could be drawn: {answer}")
    shuffled = [pairs[i] for i in rng.permutation(len(pairs))]
    return [(b, a, w) if rng.random() < 0.5 else (a, b, w) for a, b, w in shuffled]


def read_shown(
    addresses: Path,
    folder: Path,
    design: Preregistration,
    sites: Sequence[int],
    threads: int,
    memory_limit: str,
) -> dict[int, list[str]]:
    """The first addresses of each site in one random order that is the same for all sites."""
    con = duckdb.connect()
    for setting in (
        f"SET threads = {threads}",
        f"SET memory_limit = '{memory_limit}'",
        f"SET temp_directory = '{folder / 'duckdb_tmp'}'",
        "SET enable_progress_bar = false",
    ):
        con.execute(setting).fetchall()
    con.execute(
        "CREATE TABLE wanted AS SELECT unnest(?::BIGINT[]) AS site_id", [list(sites)]
    ).fetchall()
    rows = con.execute(
        f"""
        SELECT site_id, path
        FROM (
            SELECT DISTINCT site_id, path
            FROM ({usable_addresses(addresses, folder, design.truth)})
            SEMI JOIN wanted USING (site_id)
        )
        QUALIFY row_number() OVER (
            PARTITION BY site_id ORDER BY md5(path || '{design.hand_check.seed}'), path
        ) <= {design.hand_check.addresses_shown_per_site}
        """
    ).fetchall()
    shown: dict[int, list[str]] = {site: [] for site in sites}
    for site, path in rows:
        shown[site].append(path)
    return shown


def readable(path: str) -> str:
    """The address as a person reads it: percent codes decoded, invisible characters spelled out."""
    try:
        text = unquote(path, errors="strict")
    except UnicodeDecodeError:
        text = path
    return "".join(
        f"\\u{ord(c):04x}" if unicodedata.category(c) in {"Cc", "Cf", "Cs", "Co", "Zl", "Zp"} else c
        for c in text
    )


def hidden_words(name: str, ending: str, min_length: int) -> set[str]:
    """What gives a site away: its full name, its name, and its name without digits."""
    words = {name, re.sub(r"[0-9]", "", name).strip("-")}
    full = {f"{name}.{ending}"} if ending else {name}
    return full | {word for word in words if len(word) >= min_length}


def hide(text: str, words: set[str]) -> str:
    """Replace the words, longest first, whatever their case."""
    pattern = "|".join(re.escape(w) for w in sorted(words, key=lambda w: (-len(w), w)))
    return re.sub(pattern, SITE, text, flags=re.IGNORECASE)


def _check_reading(folder: Path) -> dict:
    path = folder / "reading.json"
    if not path.is_file():
        raise TablesError(f"{path} not found: read the truth first")
    report = json.loads(path.read_text(encoding="utf-8"))
    saved = folder / "truth.npz"
    if not saved.is_file() or sha256(saved) != report["truth"]["sha256"]:
        raise TablesError(f"{saved} is missing or differs from the reading")
    return report


def _same_truth(folder: Path, truth: Truth) -> None:
    """The answers must be those of the reading, not of a rule that has changed since."""
    with np.load(folder / "truth.npz") as saved:
        old = set(zip(saved["first"].tolist(), saved["second"].tolist(), strict=True))
        new = set(zip(truth.first.tolist(), truth.second.tolist(), strict=True))
        if not np.array_equal(saved["sites"], truth.sites) or old != new:
            raise TablesError("the rebuilt truth differs from the saved one")


def _names(tables: SiteTables, site: int, min_length: int) -> set[str]:
    return hidden_words(tables.name[site], tables.ending[site], min_length)


def draw(
    rules: HandCheckRules,
    design: Preregistration,
    design_path: Path = DEFAULT_PATH,
    folder: Path = DEFAULT_FOLDER,
    threads: int = 16,
    memory_limit: str = "14GB",
) -> dict[str, str]:
    """Draw the pairs, write the page, the data file and the answers; return their hashes."""
    out = folder / OUT
    if out.exists():
        raise TablesError(f"{out} exists: the pairs have already been drawn")
    report = _check_reading(folder)
    tables = load_tables(design, design_path, folder)
    record = json.loads((folder / "sites.json").read_text(encoding="utf-8"))
    domains = folder / "site_domains.parquet"
    if sha256(domains) != record["files"][domains.name]:
        raise TablesError(f"{domains} differs from its record")
    labels, chosen = load_labels(design_path, folder, len(tables))
    if report["design_sha256"] != sha256(design_path) or report["chosen"] != chosen:
        raise TablesError("the reading does not belong to this design and these clusters")
    addresses = Path(design.tables["addresses"])
    if not addresses.is_file():
        raise TablesError(f"input not found: {addresses}")

    truth = make_truth(
        *read_addresses(addresses, folder, design.truth, threads, memory_limit), design.truth
    )
    _same_truth(folder, truth)
    joined = [labels[name][truth.sites] for name in ("claim", BASELINE)]
    check = design.hand_check
    drawn = [
        (int(truth.sites[a]), int(truth.sites[b]), answer)
        for a, b, answer in draw_pairs(
            truth, joined, check.same_pairs, check.different_pairs, check.seed
        )
    ]
    sites = [site for a, b, _ in drawn for site in (a, b)]
    shown = read_shown(addresses, folder, design, sites, threads, memory_limit)
    if min(map(len, shown.values())) < design.truth.min_addresses:
        raise TablesError("a drawn site shows fewer addresses than a judged site has")

    pairs = []
    for a, b, _ in drawn:
        words = _names(tables, a, rules.min_name_length) | _names(tables, b, rules.min_name_length)
        pairs.append(
            {
                side: sorted(hide(readable(path), words) for path in shown[site])
                for side, site in (("a", a), ("b", b))
            }
        )
    data = page_json(pairs)
    tmp = folder / f"{OUT}.tmp"
    tmp.mkdir(exist_ok=True)
    for left in tmp.iterdir():
        left.unlink()
    (tmp / "pairs.json").write_text(data, encoding="utf-8", newline="\n")
    pairs_sha256 = sha256(tmp / "pairs.json")
    page = make_page(pairs, pairs_sha256, rules.meaning)
    (tmp / "pairs.html").write_text(page, encoding="utf-8", newline="\n")
    answers = {
        "pairs_sha256": pairs_sha256,
        "pairs": [
            {
                "site_ids": [a, b],
                "rule": answer,
                "joined_by": [
                    name
                    for name in ("claim", BASELINE)
                    if labels[name][a] == labels[name][b] != ALONE
                ],
            }
            for a, b, answer in drawn
        ],
    }
    (tmp / "answers.json").write_text(json.dumps(answers) + "\n", encoding="utf-8")
    for path in tmp.iterdir():
        path.chmod(0o444)
    tmp.replace(out)
    hashes = {name: sha256(out / name) for name in ("pairs.html", "pairs.json", "answers.json")}
    print(f"{len(pairs)} pairs drawn and shuffled; the truth is the one of the reading")
    for name, value in hashes.items():
        print(f"{value}  {name}")
    print("Do not open answers.json before both label files are finished.")
    return hashes


def read_labels(path: Path, labeller: str, pairs_sha256: str, count: int) -> list[str]:
    """The labels of one labeller in the order of the pairs, complete and for these pairs."""
    if not path.is_file():
        raise TablesError(f"{path} not found")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"pairs_sha256", "labeller", "labels"}:
        raise TablesError(f"{path} is not a labels file")
    if data["labeller"] != labeller:
        raise TablesError(f"{path} holds the labels of {data['labeller']!r}, not of {labeller!r}")
    if data["pairs_sha256"] != pairs_sha256:
        raise TablesError(f"{path} belongs to other pairs")
    labels = data["labels"]
    if not isinstance(labels, dict) or set(labels) != {str(i + 1) for i in range(count)}:
        raise TablesError(f"{path} must hold one label for each of the {count} pairs")
    if not set(labels.values()) <= set(LABELS):
        raise TablesError(f"{path} holds an unknown label")
    return [labels[str(i + 1)] for i in range(count)]


def _share(hits: int, of: int, confidence: float) -> dict:
    """A share with its Wilson interval; without any case there is none."""
    if not of:
        return {"agree": 0, "decided": 0, "share": None, "interval": None}
    low, high = proportion_confint(hits, of, alpha=1 - confidence, method="wilson")
    return {
        "agree": hits,
        "decided": of,
        "share": hits / of,
        "interval": [float(low), float(high)],
    }


def agreement(answers: Sequence[str], labels: dict[str, list[str]], confidence: float) -> dict:
    """Per half of the pairs: the rule against each labeller, and the labellers with each other."""
    result: dict = {}
    for half in ("same", "different"):
        rows = [i for i, answer in enumerate(answers) if answer == half]
        part: dict = {"pairs": len(rows), "rule_against": {}}
        for who, given in labels.items():
            decided = [i for i in rows if given[i] != "cannot_tell"]
            hits = sum(given[i] == half for i in decided)
            part["rule_against"][who] = {
                **_share(hits, len(decided), confidence),
                "cannot_tell": len(rows) - len(decided),
            }
        both = [i for i in rows if all(given[i] != "cannot_tell" for given in labels.values())]
        equal = sum(len({given[i] for given in labels.values()}) == 1 for i in both)
        part["between_labellers"] = {
            **_share(equal, len(both), confidence),
            "not_decided_by_both": len(rows) - len(both),
        }
        result[half] = part
    return result


def compare(rules: HandCheckRules, files: dict[str, Path], folder: Path = DEFAULT_FOLDER) -> dict:
    """Compare the finished labels of all labellers with the answers of the rule, once."""
    out = folder / OUT
    target = out / "agreement.json"
    if target.exists():
        raise TablesError(f"{target} exists: the labels have already been compared")
    if not (out / "answers.json").is_file():
        raise TablesError(f"{out / 'answers.json'} not found: draw the pairs first")
    if set(files) != set(rules.labellers):
        raise TablesError(f"labels of {', '.join(rules.labellers)} are needed")
    pairs_sha256 = sha256(out / "pairs.json")
    count = len(json.loads((out / "pairs.json").read_text(encoding="utf-8"))["pairs"])
    # All labels are checked before the answers are opened.
    labels = {who: read_labels(files[who], who, pairs_sha256, count) for who in rules.labellers}
    answers = json.loads((out / "answers.json").read_text(encoding="utf-8"))
    if answers["pairs_sha256"] != pairs_sha256 or len(answers["pairs"]) != count:
        raise TablesError("the answers belong to other pairs")
    report = {
        "pairs_sha256": pairs_sha256,
        "answers_sha256": sha256(out / "answers.json"),
        "labels_sha256": {who: sha256(files[who]) for who in rules.labellers},
        "halves": agreement([p["rule"] for p in answers["pairs"]], labels, rules.confidence),
    }
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    target.chmod(0o444)
    for who, value in report["labels_sha256"].items():
        print(f"{value}  labels of {who}")
    print("rule says | compared | agree | decided | share [interval] | not decided")
    for half, part in report["halves"].items():
        rows = [(f"rule and {who}", r, r["cannot_tell"]) for who, r in part["rule_against"].items()]
        between = part["between_labellers"]
        rows.append(("labellers with each other", between, between["not_decided_by_both"]))
        for name, r, left in rows:
            share = "none"
            if r["share"] is not None:
                low, high = r["interval"]
                share = f"{r['share']:.3f} [{low:.3f}, {high:.3f}]"
            print(f"{half} | {name} | {r['agree']} | {r['decided']} | {share} | {left}")
    print(f"saved to {target}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the truth of the site families by hand.")
    parser.add_argument("--rules", type=Path, default=RULES)
    parser.add_argument("--design", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("draw", help="draw the pairs and write the page")
    finished = commands.add_parser("compare", help="compare both label files with the rule")
    finished.add_argument("--person", type=Path, required=True)
    finished.add_argument("--ai-model", type=Path, required=True)
    args = parser.parse_args()
    try:
        rules, design = load_rules(args.rules, args.design)
        if args.command == "draw":
            draw(rules, design, args.design, args.folder)
        else:
            compare(rules, {"person": args.person, "ai_model": args.ai_model}, args.folder)
    except (RulesError, TablesError) as exc:
        raise SystemExit(f"STOP: {exc}") from exc


if __name__ == "__main__":
    main()
