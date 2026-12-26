"""What share of test and dev utterances contain a drug name from RxNorm (NIH)?

Same method as section 2.6 of notebooks/01_eda_and_data.ipynb (`lexicon_terms` with the RxNorm
prescribable list), run on the test-set manifest. RxNorm covers drugs only, so the share with any
term from the multi-category list (conditions, symptoms, anatomy, ...) is given next to it.

    python -m sunoasr.eda.testset_coverage     # writes data/testset/eda/
"""

from __future__ import annotations

from math import sqrt
from pathlib import Path

import pandas as pd

from ..catalog.lexicon import RXNORM_LEXICON, DrugMatcher, load_lexicon
from . import analysis as EA

OUT = Path("data/testset/eda")
# RxNorm ingredients that in these transcripts are lab values, foods or body chemicals.
NOT_USED_AS_DRUGS = {"creatinine", "urea", "gelatin", "choline", "lactose", "cranberry juice",
                     "prothrombin", "norepinephrine", "adenosine", "alanine", "acetylcholine",
                     "tyrosine", "histidine", "glycine", "creatine", "succinate", "angiotensin ii"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a share, in percent."""
    p, d = k / n, 1 + z * z / n
    mid, half = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (mid - half) / d, 100 * (mid + half) / d


def coverage(utts: pd.DataFrame, drugs: pd.DataFrame, terms: pd.DataFrame,
             by: list[str]) -> pd.DataFrame:
    strict = drugs[~drugs["term"].isin(NOT_USED_AS_DRUGS)]
    rows = []
    for key, g in utts.groupby(by):
        ids, n = set(g["uid"]), len(g)
        d, t = drugs[drugs["uid"].isin(ids)], terms[terms["uid"].isin(ids)]
        k = d["uid"].nunique()
        lo, hi = wilson(k, n)
        rows.append({**dict(zip(by, key)), "utterances": n, "hours": g["duration"].sum() / 3600,
                     "with_rxnorm_drug": k, "pct_rxnorm": 100 * k / n, "ci_low": lo, "ci_high": hi,
                     "pct_rxnorm_strict": 100 * strict["uid"].isin(ids).pipe(
                         lambda m: strict.loc[m, "uid"].nunique()) / n,
                     "drug_mentions": len(d), "unique_drugs": d["term"].nunique(),
                     "pct_any_medical_term": 100 * t["uid"].nunique() / n})
    return pd.DataFrame(rows).round(2)


def kazi_full_sessions(matcher: DrugMatcher) -> tuple[int, int]:
    """(rows naming a drug, all rows) over whole Kazi sessions. The test set only holds clips chosen
    for having a medical term, so its own share is not what a psychiatry visit sounds like."""
    from ..data.kazi import SHEETS, read_sheet
    hits = [bool(matcher.names_in(r["text"])) for p in SHEETS.glob("D*.tsv") for r in read_sheet(p)]
    return sum(hits), len(hits)


def chart(test: pd.DataFrame, kazi_pct: float, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"eka": "Eka (Indian)", "kazi": "Kazi (US)*", "primock57": "PriMock57 (UK)",
             "fareez": "Fareez (Canadian)", "afrispeech_dialog": "AfriSpeech-Dialog (African)",
             "ALL": "All test utterances"}
    t = test.sort_values("pct_rxnorm")
    t = pd.concat([t[t.corpus == "ALL"], t[t.corpus != "ALL"]])
    ink, dim = "#0b0b0b", "#52514e"
    fig, ax = plt.subplots(figsize=(8.4, 4.2), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    y = range(len(t))
    ax.barh(y, t.pct_rxnorm, height=0.5, color=["#898781" if c == "ALL" else "#2a78d6" for c in t.corpus])
    ax.errorbar(t.pct_rxnorm, y, xerr=[t.pct_rxnorm - t.ci_low, t.ci_high - t.pct_rxnorm], fmt="none",
                ecolor=ink, elinewidth=1, capsize=3)
    for i, row in zip(y, t.itertuples()):
        ax.text(row.ci_high + 0.25, i, f"{row.pct_rxnorm:.1f}%  ({row.with_rxnorm_drug:,} of "
                f"{row.utterances:,})", va="center", color=ink, fontsize=10)
    ax.set_yticks(list(y), [names[c] for c in t.corpus], color=ink, fontsize=10)
    ax.set_xlim(0, 15.5)
    ax.set_xticks([])
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.suptitle("Share of test utterances that name an RxNorm drug", x=0.02, ha="left",
                 color=ink, fontsize=13, fontweight="bold")
    fig.text(0.02, 0.02, "Lines show 95% intervals. *Kazi clips were chosen because they contain "
             f"medical terms;\nin its full sessions the share is {kazi_pct:.1f}%. Eka is mostly read "
             "speech, not conversation.", color=dim, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))
    fig.savefig(out, dpi=160, facecolor=fig.get_facecolor())


def main() -> None:
    utts = EA.utt_frame(Path("data/processed/manifest_testset.jsonl"),
                        Path("data/processed/splits_testset.json"))
    utts["split"] = utts["split"].replace({"val": "dev"})
    utts["style"] = ["read" if "read_speech" in f else "conversation" for f in utts["flags"]]
    rxnorm = DrugMatcher(load_lexicon(RXNORM_LEXICON))
    drugs = EA.lexicon_terms(utts, rxnorm)
    terms = EA.lexicon_terms(utts, DrugMatcher(load_lexicon(Path("data/lexicons/terms_v2.tsv"))))
    OUT.mkdir(parents=True, exist_ok=True)
    by_source = coverage(utts, drugs, terms, ["split", "corpus"])
    total = coverage(utts, drugs, terms, ["split"]).assign(corpus="ALL")
    pd.concat([by_source, total])[by_source.columns].to_csv(OUT / "rxnorm_coverage.csv", index=False)
    coverage(utts, drugs, terms, ["split", "corpus", "style", "speaker"]).to_csv(
        OUT / "rxnorm_coverage_by_speaker.csv", index=False)
    (drugs.groupby(["split", "corpus", "term"]).size().rename("mentions").reset_index()
     .sort_values(["split", "corpus", "mentions"], ascending=[True, True, False])
     .to_csv(OUT / "rxnorm_drugs_found.csv", index=False))
    both = pd.concat([by_source, total])
    k, n = kazi_full_sessions(rxnorm)
    chart(both[both.split == "test"], 100 * k / n, OUT / "rxnorm_coverage.png")
    print(both.to_string(index=False))
    print(f"Kazi, full sessions: {k} of {n} rows name a drug ({100 * k / n:.2f}%)")


if __name__ == "__main__":
    main()
