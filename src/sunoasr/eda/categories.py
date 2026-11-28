"""One category scheme shared by the scispaCy tagger, the Claude annotator,
and the analysis code, so their outputs can be compared term for term.

UMLS semantic types (TUIs) -> our categories. Only types that matter for
clinical speech are mapped; everything else is dropped. T033 "Finding" is
deliberately NOT mapped: in conversational text it fires on ordinary words
("well", "fine", "better") and swamps every count.
"""

CATEGORIES = ("medication", "condition", "symptom", "anatomy", "procedure",
              "test", "device", "substance")

# Drug weight first: a concept with both a drug and a substance type is a drug.
TUI_CATEGORY = {
    # medication
    "T121": "medication",   # Pharmacologic Substance
    "T200": "medication",   # Clinical Drug
    "T195": "medication",   # Antibiotic
    "T127": "medication",   # Vitamin
    # condition / diagnosis
    "T047": "condition",    # Disease or Syndrome
    "T191": "condition",    # Neoplastic Process
    "T046": "condition",    # Pathologic Function
    "T048": "condition",    # Mental or Behavioral Dysfunction
    "T037": "condition",    # Injury or Poisoning
    "T019": "condition",    # Congenital Abnormality
    "T020": "condition",    # Acquired Abnormality
    "T190": "condition",    # Anatomical Abnormality
    # symptom
    "T184": "symptom",      # Sign or Symptom
    # anatomy
    "T017": "anatomy",      # Anatomical Structure
    "T022": "anatomy",      # Body System
    "T023": "anatomy",      # Body Part, Organ, or Organ Component
    "T024": "anatomy",      # Tissue
    "T029": "anatomy",      # Body Location or Region
    "T030": "anatomy",      # Body Space or Junction
    # procedures and tests
    "T061": "procedure",    # Therapeutic or Preventive Procedure
    "T058": "procedure",    # Health Care Activity
    "T060": "test",         # Diagnostic Procedure
    "T059": "test",         # Laboratory Procedure
    "T034": "test",         # Laboratory or Test Result
    "T201": "test",         # Clinical Attribute (blood pressure, BMI)
    # devices
    "T074": "device",       # Medical Device
    # non-drug substances (alcohol, nicotine, allergens)
    "T109": "substance",    # Organic Chemical
    "T131": "substance",    # Hazardous or Poisonous Substance
    "T197": "substance",    # Inorganic Chemical
}

_PRIORITY = {c: i for i, c in enumerate(CATEGORIES)}


def category_for(tuis) -> str | None:
    """Highest-priority category among a concept's semantic types."""
    cats = [TUI_CATEGORY[t] for t in tuis if t in TUI_CATEGORY]
    return min(cats, key=_PRIORITY.__getitem__) if cats else None


# Mentions the scispaCy linker reliably gets wrong in conversation: discourse
# words and very short tokens that happen to be UMLS synonyms ("ok" is a
# gene, "today" a temporal concept, "back" a body part only sometimes).
STOP_MENTIONS = {
    "ok", "okay", "yes", "yeah", "no", "well", "right", "left", "fine", "good",
    "today", "time", "times", "day", "days", "week", "weeks", "thing", "things",
    "bit", "lot", "kind", "sort", "feel", "feeling", "doctor", "patient",
    "mum", "mom", "dad", "work", "home", "house", "help", "hi", "hello", "um",
    "uh", "mm", "hmm", "sure", "great", "thanks", "thank you", "please",
    "normal", "problem", "problems", "issue", "issues", "history", "family",
    # false positives found in the Claude-vs-scispaCy disagreement review:
    # filler ("mmm" -> myelofibrosis), everyday words, and generic umbrella words
    "mmm", "mhm", "water", "exposure", "medication", "medications", "pharmacy",
    "test", "tests", "investigation", "investigations",
}

# Category weights for clip selection (sunoasr.eda.analysis.select_clips):
# drug names are what the adapter is about, so they dominate.
SELECTION_WEIGHTS = {"medication": 3.0, "condition": 1.5, "symptom": 1.0,
                     "procedure": 1.0, "test": 1.0, "device": 0.5,
                     "anatomy": 0.5, "substance": 0.25}
