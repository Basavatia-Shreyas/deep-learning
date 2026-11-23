"""Score hypotheses. No GPU, instant, run it as often as you like.

    python -m sunoasr.eval.score \\
        --manifest data/processed/manifest.jsonl \\
        --hyps results/b1.jsonl results/b2.jsonl results/b4.jsonl results/adapter.jsonl \\
        --baseline results/b1.jsonl \\
        --out results/table.md

Produces the results table, and for every arm other than the baseline a paired
bootstrap against it. The two columns to read together are `medication_er` and
`over_correction_rate`: an arm that improves the first while raising the second
has not improved anything, it has relocated the error to where the headline
metric cannot see it.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from ..catalog.lexicon import DrugMatcher, default_lexicon
from ..data.segment import read_manifest
from ..metrics import (Scored, corpus_report, paired_bootstrap_delta,
                       bootstrap_ci, error_table, score_utterance, stat_category,
                       stat_over_correction, stat_wer)
from ..normalize import atomize, normalize_for_scoring

HEADLINE = ["wer", "medication_er", "dosage_er", "negation_er",
            "laterality_er", "temporal_er", "over_correction_rate"]


def load_hyps(path: Path) -> dict[str, dict]:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[r["uid"]] = r
    return out


def score_arm(manifest_by_uid, hyps: dict[str, dict], *, matcher: DrugMatcher,
              drop_fillers: bool) -> list[Scored]:
    phrases = matcher.phrases()
    lexicon = [e.name for e in matcher.entries]
    scored: list[Scored] = []
    missing = 0
    for uid, h in hyps.items():
        u = manifest_by_uid.get(uid)
        if u is None:
            missing += 1
            continue
        ref = atomize(normalize_for_scoring(u.text, drop_fillers=drop_fillers),
                      phrases)
        hyp = atomize(normalize_for_scoring(h.get("hyp", ""),
                                            drop_fillers=drop_fillers), phrases)
        scored.append(score_utterance(
            uid, u.encounter_id, ref.split(), hyp.split(),
            drug_lexicon=lexicon, catalog=h.get("catalog", [])))
    if missing:
        print(f"WARNING: {missing} hypotheses had no manifest entry (stale "
              "hypothesis file? different split?)")
    return scored


def fmt(x: float) -> str:
    return "--" if (x is None or (isinstance(x, float) and math.isnan(x))) \
        else f"{100 * x:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--hyps", type=Path, nargs="+", required=True)
    ap.add_argument("--baseline", type=Path, default=None,
                    help="hypothesis file to compare the others against")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--drop-fillers", action="store_true")
    ap.add_argument("--confusions", type=int, default=15)
    ap.add_argument("--corpus", default=None,
                    help="score only this corpus (the test split mixes both; "
                         "report each separately as well as pooled)")
    a = ap.parse_args()

    utts = read_manifest(a.manifest)
    all_uids = {u.uid for u in utts}
    if a.corpus:
        utts = [u for u in utts if u.corpus == a.corpus]
        if not utts:
            raise SystemExit(f"no utterances for corpus {a.corpus!r}")
    by_uid = {u.uid: u for u in utts}
    matcher = DrugMatcher(default_lexicon())

    arms: dict[str, list[Scored]] = {}
    reports: dict[str, dict] = {}
    for p in a.hyps:
        hyps = load_hyps(p)
        # Drop hypotheses from other corpora silently; keep truly unknown
        # uids so score_arm still warns about stale hypothesis files.
        hyps = {k: v for k, v in hyps.items() if k in by_uid or k not in all_uids}
        s = score_arm(by_uid, hyps, matcher=matcher, drop_fillers=a.drop_fillers)
        if not s:
            print(f"skipping {p}: nothing scored")
            continue
        name = p.stem
        arms[name] = s
        reports[name] = corpus_report(s)
        print(f"{name}: {len(s)} utterances scored")

    if not arms:
        raise SystemExit("no arms scored")

    lines = ["| arm | " + " | ".join(h.replace('_', ' ') for h in HEADLINE) + " |",
             "|" + "---|" * (len(HEADLINE) + 1)]
    for name, rep in reports.items():
        lines.append("| " + name + " | "
                     + " | ".join(fmt(rep.get(h)) for h in HEADLINE) + " |")
    table = "\n".join(lines)
    print("\nAll values are percentages. Lower is better for every column.\n")
    print(table)

    # 95% CIs on the headline metrics, clustered by encounter.
    stats = {"wer": stat_wer, "over_correction_rate": stat_over_correction}
    for cat in ("medication", "dosage", "negation", "laterality", "temporal"):
        stats[f"{cat}_er"] = stat_category(cat)

    ci_block = ["", "### 95% CIs (bootstrap over encounters)", "",
                "| arm | metric | point | lo | hi |", "|---|---|---|---|---|"]
    for name, s in arms.items():
        for metric, fn in stats.items():
            pt, lo, hi = bootstrap_ci(s, fn, n_boot=a.n_boot, seed=0)
            ci_block.append(f"| {name} | {metric} | {fmt(pt)} | {fmt(lo)} | {fmt(hi)} |")

    delta_block: list[str] = []
    if a.baseline is not None:
        bname = a.baseline.stem
        if bname not in arms:
            print(f"WARNING: baseline {bname} not among the scored arms")
        else:
            delta_block = ["", f"### Paired deltas vs `{bname}` "
                               "(negative = better)", "",
                           "| arm | metric | delta | lo | hi | p |",
                           "|---|---|---|---|---|---|"]
            for name, s in arms.items():
                if name == bname:
                    continue
                for metric, fn in stats.items():
                    try:
                        r = paired_bootstrap_delta(arms[bname], s, fn,
                                                   n_boot=a.n_boot, seed=0)
                    except ValueError as e:
                        delta_block.append(f"| {name} | {metric} | ERROR: {e} |")
                        continue
                    delta_block.append(
                        f"| {name} | {metric} | {fmt(r['delta'])} | "
                        f"{fmt(r['lo'])} | {fmt(r['hi'])} | "
                        f"{r['p_two_sided']:.3f} |")

    conf_block: list[str] = []
    if a.confusions:
        conf_block = ["", "### Top confusions", ""]
        for name, s in arms.items():
            conf_block.append(f"**{name}**: " + ", ".join(
                f"`{r}`->`{h}` ({n})" for r, h, n in error_table(s, a.confusions)))

    doc = "\n".join(["# Results", "",
                     "All values are percentages; lower is better.", "",
                     table] + ci_block + delta_block + conf_block) + "\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(doc)
        print(f"\nwrote {a.out}")
    if a.json_out:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(json.dumps(reports, indent=2))
        print(f"wrote {a.json_out}")
    print("\n".join(ci_block + delta_block))


if __name__ == "__main__":
    main()
