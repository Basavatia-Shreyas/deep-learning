"""Second annotator: Claude reads transcript chunks and lists medical terms.

Why a second annotator at all: scispaCy matches dictionary names, so it misses
misspellings ("paracetemol"), lay terms ("water pill", "puffer") and brand
names it has no synonym for, and it fires on ordinary words that happen to be
UMLS synonyms. Claude reads the surrounding conversation, so it catches the
first group and rejects the second. Comparing the two (analysis.agreement)
turns the EDA into a validated annotation instead of one tool's opinion.

Determinism and auditability:
  * structured output (JSON schema) -- no free-text parsing;
  * every returned term must appear VERBATIM in its line; terms that do not
    are discarded and counted (`n_rejected`), never "fixed";
  * results are cached per chunk under a key that includes the prompt
    version and model, so re-running is free and a prompt change is a new run.

Providers: the Claude API (ANTHROPIC_API_KEY) or Claude in Amazon Bedrock
(AWS_BEARER_TOKEN_BEDROCK or normal AWS credentials, plus AWS_REGION). Set
SUNOASR_LLM_PROVIDER=anthropic|bedrock to force one. Model names stay in
first-party form ("claude-opus-5-5") everywhere -- cache keys included -- and
get the "anthropic." prefix only when the request goes to Bedrock.

Cost control: `estimate_cost` counts tokens on sample chunks before you run
anything; `annotate` takes `max_chunks` so you can start with a sample.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

from .categories import CATEGORIES

PROMPT_VERSION = "v1"
DEFAULT_MODEL = "claude-opus-5-5"
# USD per million tokens (input, output) -- from the Claude API model table.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0),
          "claude-haiku-5-5": (0.10, 0.50)}

SYSTEM = f"""You annotate medical terminology in transcripts of spoken \
doctor-patient conversations and medical speech. The transcripts were typed \
by humans and contain misspellings, lay language and brand names.

You receive numbered lines. For every medical term in every line, return one \
entry with:
- line: the line number.
- text: the term copied EXACTLY as it appears in that line, same spelling and \
case, including any misspelling. Never correct it here.
- category: one of {", ".join(CATEGORIES)}.
- canonical: the standard name. For drugs use the generic name in lowercase \
(Tylenol -> acetaminophen, puffer -> salbutamol only if the context makes the \
drug clear, otherwise "inhaler"). For misspellings give the correct spelling. \
For other terms use the usual clinical term in lowercase.
- misspelled: true only if `text` is a misspelling of a real medical term.

Categories:
- medication: drug names (generic or brand), drug classes ("antibiotics", \
"blood thinners"), and lay names for drugs ("water pill").
- condition: diseases, diagnoses, injuries ("asthma", "broken wrist").
- symptom: what the patient experiences ("headache", "short of breath", \
"dizzy", "chest pain").
- anatomy: body parts and regions ("left knee", "chest", "lungs").
- procedure: treatments and surgeries ("appendectomy", "physio", "stitches").
- test: investigations and their results ("x-ray", "blood test", "blood \
pressure", "ECG").
- device: medical devices ("inhaler", "crutches", "pacemaker").
- substance: non-drug substances relevant to health ("alcohol", "cigarettes", \
"cannabis", "peanuts" as an allergen).

Rules:
- Annotate the shortest span that names the term ("knee" in "my knee hurts"; \
"chest pain" as one symptom).
- Skip numbers, doses, frequencies, durations and laterality words on their \
own; they are scored separately.
- Skip generic words that are only medical in a loose sense ("feel", \
"better", "doctor", "appointment", "medicine" on its own).
- If a line has no medical terms, return nothing for it.
- Return every occurrence, including repeats on different lines."""

SCHEMA = {
    "type": "object",
    "properties": {"terms": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "line": {"type": "integer"},
            "text": {"type": "string"},
            "category": {"type": "string", "enum": list(CATEGORIES)},
            "canonical": {"type": "string"},
            "misspelled": {"type": "boolean"},
        },
        "required": ["line", "text", "category", "canonical", "misspelled"],
        "additionalProperties": False}}},
    "required": ["terms"],
    "additionalProperties": False,
}


def make_chunks(utts: Iterable[dict], max_lines: int = 60) -> list[list[dict]]:
    """Group utterances (dicts with uid, encounter_id, text) into chunks of
    consecutive lines from ONE encounter, so the model sees context."""
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    for u in utts:
        if cur and (u["encounter_id"] != cur[-1]["encounter_id"] or len(cur) >= max_lines):
            chunks.append(cur)
            cur = []
        cur.append(u)
    if cur:
        chunks.append(cur)
    return chunks


def chunk_key(chunk: list[dict], model: str) -> str:
    h = hashlib.sha256()
    h.update(f"{PROMPT_VERSION}|{model}|".encode())
    for u in chunk:
        h.update(f"{u['uid']}\t{u['text']}\n".encode())
    return h.hexdigest()[:20]


def render(chunk: list[dict]) -> str:
    return "\n".join(f"[{i}] {u['text']}" for i, u in enumerate(chunk, 1))


def validate(chunk: list[dict], terms: list[dict]) -> tuple[list[dict], int]:
    """Keep terms whose text occurs verbatim (case-insensitive) in their line."""
    kept, rejected = [], 0
    for t in terms:
        i = t.get("line", 0)
        if not (1 <= i <= len(chunk)):
            rejected += 1
            continue
        line = chunk[i - 1]["text"]
        pos = line.lower().find(str(t.get("text", "")).lower())
        if not t.get("text") or pos < 0:
            rejected += 1
            continue
        kept.append({"uid": chunk[i - 1]["uid"], "start": pos,
                     "end": pos + len(t["text"]), "text": line[pos:pos + len(t["text"])],
                     "category": t["category"], "canonical": t["canonical"].lower().strip(),
                     "misspelled": bool(t["misspelled"])})
    return kept, rejected


def provider() -> str:
    p = os.environ.get("SUNOASR_LLM_PROVIDER", "").lower()
    if p in ("anthropic", "bedrock"):
        return p
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("AWS_BEARER_TOKEN_BEDROCK") or os.environ.get("AWS_ACCESS_KEY_ID"):
        return "bedrock"
    raise RuntimeError("No Claude credentials: set ANTHROPIC_API_KEY, or "
                       "AWS_BEARER_TOKEN_BEDROCK + AWS_REGION for Bedrock.")


def wire_model(model: str) -> str:
    """Model id as the provider expects it (Bedrock adds an `anthropic.` prefix)."""
    if provider() == "bedrock" and not model.startswith("anthropic."):
        return f"anthropic.{model}"
    return model


def _client():
    import anthropic
    if provider() == "bedrock":
        # Claude in Amazon Bedrock (bedrock-mantle, Messages API). Credentials:
        # AWS_BEARER_TOKEN_BEDROCK first, then the normal AWS credential chain.
        return anthropic.AnthropicBedrockMantle(aws_region=os.environ.get("AWS_REGION"))
    return anthropic.Anthropic()


def _request(client, chunk: list[dict], model: str):
    kw = dict(
        model=wire_model(model),
        max_tokens=16000,
        system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        output_config={"effort": "low",
                       "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": render(chunk)}],
    )
    if provider() == "bedrock":
        # Server-side fallback isn't offered on Bedrock; a refusal is recorded
        # as status "refusal" (rare for clinical text).
        return client.messages.create(**kw)
    # Claude API: if a safety classifier declines, the API retries on a
    # fallback model inside the same call instead of returning nothing.
    return client.beta.messages.create(
        betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kw)


def annotate_chunk(client, chunk: list[dict], model: str) -> dict:
    resp = _request(client, chunk, model)
    if resp.stop_reason == "refusal":
        return {"status": "refusal", "terms": [], "n_rejected": 0}
    if resp.stop_reason == "max_tokens":
        return {"status": "max_tokens", "terms": [], "n_rejected": 0}
    text = next((b.text for b in resp.content if b.type == "text"), "")
    raw = json.loads(text).get("terms", [])
    kept, rejected = validate(chunk, raw)
    u = resp.usage
    return {"status": "ok", "terms": kept, "n_rejected": rejected,
            "usage": {"input": u.input_tokens, "output": u.output_tokens,
                      "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0}}


def estimate_cost(chunks: list[list[dict]], model: str = DEFAULT_MODEL,
                  n_sample: int = 5, output_ratio: float = 0.35) -> dict:
    """Count input tokens on a few chunks, extrapolate. Output tokens are a
    guess (`output_ratio` x input); check real usage after a small run.
    Prices are Claude API list prices; Bedrock pricing may differ."""
    client = _client()
    step = max(1, len(chunks) // n_sample)
    sample = chunks[::step][:n_sample]
    toks = []
    for c in sample:
        try:
            r = client.messages.count_tokens(
                model=wire_model(model), system=SYSTEM,
                messages=[{"role": "user", "content": render(c)}])
            toks.append(r.input_tokens)
        except Exception as e:      # token counting may not be offered on every provider
            print(f"count_tokens unavailable ({type(e).__name__}); estimating ~3.5 chars/token")
            toks.append((len(SYSTEM) + len(render(c))) / 3.5)
    per = sum(toks) / len(toks)
    pin, pout = PRICES.get(model, (float("nan"), float("nan")))
    tin = per * len(chunks)
    tout = tin * output_ratio
    return {"chunks": len(chunks), "input_tokens_per_chunk": round(per),
            "est_input_tokens": int(tin), "est_output_tokens": int(tout),
            "est_usd": round(tin / 1e6 * pin + tout / 1e6 * pout, 2), "model": model,
            "provider": provider()}


def annotate(chunks: list[list[dict]], out_path: Path, model: str = DEFAULT_MODEL,
             max_chunks: int | None = None, workers: int = 4) -> dict:
    """Annotate chunks, appending one JSON line per chunk to out_path.
    Already-cached chunks (same key) are skipped, so this is resumable."""
    import anthropic

    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for l in open(out_path, encoding="utf-8"):
            if l.strip():
                done.add(json.loads(l)["key"])
    todo = [(chunk_key(c, model), c) for c in chunks]
    todo = [(k, c) for k, c in todo if k not in done]
    if max_chunks is not None:
        todo = todo[:max_chunks]
    client = _client()
    lock = threading.Lock()
    stats = {"done": 0, "errors": 0, "input": 0, "output": 0, "rejected": 0}

    def work(k, c):
        try:
            res = annotate_chunk(client, c, model)
        except (anthropic.BadRequestError, anthropic.AuthenticationError,
                anthropic.PermissionDeniedError, anthropic.NotFoundError):
            raise                                    # config problem: stop
        except (anthropic.RateLimitError, anthropic.APIStatusError,
                anthropic.APIConnectionError, json.JSONDecodeError) as e:
            return k, c, {"status": f"error:{type(e).__name__}", "terms": [],
                          "n_rejected": 0}
        return k, c, res

    with ThreadPoolExecutor(workers) as ex, open(out_path, "a", encoding="utf-8") as fh:
        futs = [ex.submit(work, k, c) for k, c in todo]
        for i, f in enumerate(as_completed(futs), 1):
            k, c, res = f.result()
            if not res["status"].startswith("error"):
                rec = {"key": k, "model": model, "prompt_version": PROMPT_VERSION,
                       "uids": [u["uid"] for u in c], **res}
                with lock:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
            with lock:
                stats["done"] += 1
                stats["errors"] += res["status"].startswith("error")
                stats["rejected"] += res.get("n_rejected", 0)
                stats["input"] += res.get("usage", {}).get("input", 0)
                stats["output"] += res.get("usage", {}).get("output", 0)
            if i % 25 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} chunks, errors={stats['errors']}, "
                      f"tokens in/out={stats['input']}/{stats['output']}", flush=True)
    pin, pout = PRICES.get(model, (0.0, 0.0))
    stats["usd"] = round(stats["input"] / 1e6 * pin + stats["output"] / 1e6 * pout, 2)
    stats["skipped_cached"] = len(done)
    return stats


def load_annotations(path: Path) -> tuple[list[dict], set[str]]:
    """(term rows, set of uids that were annotated -- including ones with no terms)."""
    terms, covered = [], set()
    if not path.exists():
        return terms, covered
    for l in open(path, encoding="utf-8"):
        if not l.strip():
            continue
        rec = json.loads(l)
        covered.update(rec["uids"])
        terms += rec["terms"]
    return terms, covered
