"""Turn a patient's medical record into a biasing catalog.

This is the module that makes the method a product feature rather than an
experiment.  At inference time Suno has the patient's record; this converts it
into the ordered list of strings the adapter conditions on.

Supported inputs
----------------
1. FHIR R4 Bundle JSON  -- what an EHR actually hands you (Epic/Cerner on FHIR,
   Apple HealthKit clinical records, Synthea synthetic patients).
2. A flat dict / JSON   -- for tests and for the synthetic patients used in the
   staleness experiment.

The resources that matter
-------------------------
    MedicationRequest     prescriptions (the main source)
    MedicationStatement   patient-reported meds, incl. OTC
    MedicationDispense    what the pharmacy actually gave out
    AllergyIntolerance    drug names that MUST be transcribed correctly
    Condition             problem list -> disease terms, not drugs

STATUS AND DATE FILTERING IS THE POINT, NOT AN OPTION
-----------------------------------------------------
A real record contains stopped, completed and entered-in-error medications
going back years.  Dumping all of them gives you a 60-entry catalog of mostly
wrong answers, which is precisely the condition the staleness experiment (E3)
measures.  `to_catalog` defaults to active-only because that is the honest
production configuration; `staleness_variant` deliberately degrades it so you
can report the curve.

PHI note: nothing here logs record contents.  Keep it that way -- a debug
print of a catalog is a disclosure.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..normalize import normalize_for_scoring

RXNORM_SYSTEMS = (
    "http://www.nlm.nih.gov/research/umls/rxnorm",
    "https://www.nlm.nih.gov/research/umls/rxnorm",
)
SNOMED_SYSTEM = "http://snomed.info/sct"

MED_RESOURCES = ("MedicationRequest", "MedicationStatement", "MedicationDispense")
ACTIVE_MED_STATUSES = {"active", "on-hold", "intended", "in-progress", "completed-active"}
INACTIVE_MED_STATUSES = {"stopped", "completed", "cancelled", "entered-in-error",
                         "draft", "unknown", "not-taken"}


@dataclass(frozen=True)
class MedEntry:
    name: str                      # normalized display name
    rxcui: str | None = None
    status: str = "unknown"
    authored_on: _dt.date | None = None
    source: str = "MedicationRequest"
    dose_text: str | None = None

    @property
    def is_active(self) -> bool:
        return self.status in ACTIVE_MED_STATUSES


@dataclass
class PatientRecord:
    patient_id: str
    medications: list[MedEntry] = field(default_factory=list)
    allergies: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    procedures: list[str] = field(default_factory=list)
    tests: list[str] = field(default_factory=list)

    def active_medications(self) -> list[MedEntry]:
        return [m for m in self.medications if m.is_active]

    def to_catalog(
        self,
        *,
        active_only: bool = True,
        include_allergies: bool = True,
        include_conditions: bool = False,
        as_of: _dt.date | None = None,
        as_of_inclusive: bool = False,
        max_entries: int = 100,
    ) -> list[str]:
        """Build the catalog: a deduplicated, ordered list of strings.

        Args:
            as_of: drop medications authored ON OR AFTER this date. Set it to
                the ENCOUNTER date, never to today -- otherwise the catalog
                contains drugs prescribed at the visit you are transcribing and
                you have leaked the answer into the input. This is the single
                easiest way to accidentally fake a good result.

                The boundary is EXCLUSIVE by default, and that is the whole
                point: a prescription written during the consultation carries
                that consultation's date, so an inclusive `<=` leaves it in the
                catalog and the model is handed the answer to the sentence it
                is about to transcribe. The leak is invisible in every metric;
                it just makes the method look excellent.
            as_of_inclusive: keep same-day medications. Only for a genuinely
                prospective setting where the record is read BEFORE the visit
                begins, and say so in the paper if you use it.
            max_entries: hard cap. 100 matches Apple's documented
                `contextualStrings` limit, so a catalog that fits here also fits
                the on-device baseline. Ordering below decides what survives.
        """
        meds = self.active_medications() if active_only else list(self.medications)
        if as_of is not None:
            meds = [m for m in meds
                    if m.authored_on is None
                    or (m.authored_on <= as_of if as_of_inclusive
                        else m.authored_on < as_of)]

        # Order: most recent first, undated last. The cap truncates the tail,
        # so the ordering is what determines which drugs you keep.
        meds.sort(key=lambda m: (m.authored_on is None,
                                 -(m.authored_on.toordinal() if m.authored_on else 0)))

        out: list[str] = []
        seen: set[str] = set()

        def _add(s: str) -> None:
            n = normalize_for_scoring(s)
            if n and n not in seen:
                seen.add(n)
                out.append(n)

        for m in meds:
            _add(m.name)
        if include_allergies:
            for a in self.allergies:
                _add(a)
        if include_conditions:
            for c in self.conditions:
                _add(c)
        return out[:max_entries]


# --------------------------------------------------------------------------
# FHIR parsing
# --------------------------------------------------------------------------

def _parse_date(s: Any) -> _dt.date | None:
    if not isinstance(s, str) or not s:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return _dt.datetime.strptime(s[:len(fmt.replace("%Y", "2000"))], fmt).date()
        except ValueError:
            continue
    try:                                     # full instant: 2024-03-02T10:00:00Z
        return _dt.datetime.fromisoformat(s.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _codeable_name(cc: dict | None) -> tuple[str | None, str | None]:
    """(display_name, rxcui) from a CodeableConcept, preferring RxNorm."""
    if not isinstance(cc, dict):
        return None, None
    rxcui = None
    display = cc.get("text")
    for coding in cc.get("coding", []) or []:
        if not isinstance(coding, dict):
            continue
        if coding.get("system") in RXNORM_SYSTEMS:
            rxcui = coding.get("code") or rxcui
            display = coding.get("display") or display
            break
        display = display or coding.get("display")
    return (display or None), rxcui


def _dose_text(res: dict) -> str | None:
    for di in res.get("dosageInstruction", []) or []:
        if isinstance(di, dict) and di.get("text"):
            return str(di["text"])
    di = res.get("dosage")
    if isinstance(di, list) and di and isinstance(di[0], dict):
        return di[0].get("text")
    return None


def _iter_resources(bundle: dict) -> Iterable[dict]:
    for entry in bundle.get("entry", []) or []:
        res = entry.get("resource") if isinstance(entry, dict) else None
        if isinstance(res, dict):
            yield res


def parse_fhir_bundle(bundle: dict | str | Path, *, patient_id: str | None = None
                      ) -> PatientRecord:
    """Parse a FHIR R4 Bundle into a PatientRecord.

    Tolerant by design: unknown resource types, missing codings and absent
    dates are skipped rather than raised, because real bundles are messy and a
    crash mid-corpus costs you a whole run.  What it will NOT do is silently
    invent a medication name -- a resource with no resolvable name is dropped
    and counted in `parse_fhir_bundle.dropped`.
    """
    if isinstance(bundle, (str, Path)):
        with open(bundle, encoding="utf-8") as fh:
            bundle = json.load(fh)
    assert isinstance(bundle, dict), "bundle must be a dict or a path to JSON"

    pid = patient_id
    meds: list[MedEntry] = []
    allergies: list[str] = []
    conditions: list[str] = []
    dropped = 0

    for res in _iter_resources(bundle):
        rtype = res.get("resourceType")

        if rtype == "Patient" and pid is None:
            pid = res.get("id")

        elif rtype in MED_RESOURCES:
            name, rxcui = _codeable_name(res.get("medicationCodeableConcept"))
            if name is None:
                # medicationReference -> contained Medication resource
                ref = (res.get("medicationReference") or {}).get("reference", "")
                target_id = ref.split("/")[-1].lstrip("#")
                for c in res.get("contained", []) or []:
                    if isinstance(c, dict) and c.get("id") == target_id:
                        name, rxcui = _codeable_name(c.get("code"))
                        break
            if name is None:
                dropped += 1
                continue
            status = str(res.get("status") or "unknown").lower()
            date = (_parse_date(res.get("authoredOn"))
                    or _parse_date((res.get("effectivePeriod") or {}).get("start"))
                    or _parse_date(res.get("effectiveDateTime"))
                    or _parse_date(res.get("whenHandedOver")))
            meds.append(MedEntry(
                name=normalize_for_scoring(name), rxcui=rxcui, status=status,
                authored_on=date, source=str(rtype), dose_text=_dose_text(res)))

        elif rtype == "AllergyIntolerance":
            name, _ = _codeable_name(res.get("code"))
            if name:
                allergies.append(normalize_for_scoring(name))
            else:
                dropped += 1

        elif rtype == "Condition":
            name, _ = _codeable_name(res.get("code"))
            clinical = ((res.get("clinicalStatus") or {}).get("coding") or [{}])
            cstat = (clinical[0].get("code") if clinical else None) or "active"
            if name and cstat in ("active", "recurrence", "relapse"):
                conditions.append(normalize_for_scoring(name))
            elif not name:
                dropped += 1

    parse_fhir_bundle.dropped = dropped          # type: ignore[attr-defined]
    return PatientRecord(patient_id=pid or "unknown", medications=meds,
                         allergies=_dedup(allergies), conditions=_dedup(conditions))


def _dedup(xs: Sequence[str]) -> list[str]:
    out, seen = [], set()
    for x in xs:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def parse_simple_record(d: dict) -> PatientRecord:
    """Parse the flat format used by tests and synthetic patients.

        {"patient_id": "p1",
         "medications": [{"name": "lisinopril", "status": "active",
                          "authored_on": "2024-01-05"}, "metformin"],
         "allergies": ["penicillin"],
         "conditions": ["type 2 diabetes"]}

    A bare string is treated as an active medication with no date.

    `conditions`, `procedures`, `tests` and `allergies` may also be objects with a "name" and a
    "date" (the test-set records). Conditions marked "resolved" are skipped, as in the FHIR path.
    """
    def names(key: str) -> list[str]:
        out = []
        for x in d.get(key, []) or []:
            if isinstance(x, dict):
                if str(x.get("status", "active")).lower() in ("resolved", "entered-in-error"):
                    continue
                x = x.get("name", "")
            out.append(normalize_for_scoring(x))
        return _dedup(out)

    meds: list[MedEntry] = []
    for m in d.get("medications", []) or []:
        if isinstance(m, str):
            meds.append(MedEntry(name=normalize_for_scoring(m), status="active"))
        elif isinstance(m, dict):
            meds.append(MedEntry(
                name=normalize_for_scoring(m.get("name", "")),
                rxcui=m.get("rxcui"),
                status=str(m.get("status", "active")).lower(),
                authored_on=_parse_date(m.get("authored_on")),
                dose_text=m.get("dose_text"),
            ))
    meds = [m for m in meds if m.name]
    return PatientRecord(
        patient_id=str(d.get("patient_id", "unknown")),
        medications=meds,
        allergies=names("allergies"), conditions=names("conditions"),
        procedures=names("procedures"), tests=names("tests"),
    )


def load_record(path: str | Path) -> PatientRecord:
    """Load either format, detected by the presence of 'resourceType'."""
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    if d.get("resourceType") == "Bundle":
        return parse_fhir_bundle(d)
    return parse_simple_record(d)


# --------------------------------------------------------------------------
# Experiment E3: staleness
# --------------------------------------------------------------------------

def staleness_variant(
    record: PatientRecord,
    *,
    mode: str,
    encounter_date: _dt.date | None = None,
    rng=None,
    max_entries: int = 100,
) -> list[str]:
    """Catalogs that degrade the way real records degrade.

    Modes:
        'fresh'      active meds as of the encounter date  (the ceiling)
        'stale'      active meds as of 12 months earlier   (misses new drugs)
        'all_history'every med ever recorded, active or not (realistic worst case)
        'dropped'    fresh, minus one randomly chosen active med
                     (the drug under discussion may be the missing one)
        'empty'      no catalog at all                     (the floor)

    'fresh' and 'empty' bracket the result; the three in between are what a
    deployed system actually sees.  Reporting only 'fresh' overstates the
    method and a reviewer will say so.
    """
    import random as _random
    rng = rng or _random.Random(0)
    enc = encounter_date or _dt.date.today()

    if mode == "empty":
        return []
    if mode == "fresh":
        return record.to_catalog(active_only=True, as_of=enc, max_entries=max_entries)
    if mode == "stale":
        cutoff = enc.replace(year=enc.year - 1)
        return record.to_catalog(active_only=True, as_of=cutoff, max_entries=max_entries)
    if mode == "all_history":
        return record.to_catalog(active_only=False, as_of=enc, max_entries=max_entries)
    if mode == "dropped":
        cat = record.to_catalog(active_only=True, as_of=enc, max_entries=max_entries)
        if len(cat) <= 1:
            return []
        i = rng.randrange(len(cat))
        return cat[:i] + cat[i + 1:]
    raise ValueError(f"unknown staleness mode {mode!r}")
