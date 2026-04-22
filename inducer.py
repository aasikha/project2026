"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          Knowledge Inducer  —  Fully Offline  ·  Ollama Local LLM          ║
║                                                                              ║
║  Processes a ~1000-page computer-science textbook PDF into a structured      ║
║  concept knowledge base stored as a single knowledge.json file.              ║
║                                                                              ║
║  Prerequisites (one-time setup)                                              ║
║  ─────────────────────────────                                               ║
║  1. Install Ollama          https://ollama.com/download                      ║
║  2. Pull the model          ollama pull llama3:8b                            ║
║  3. Python packages         pip install PyMuPDF spacy requests               ║
║  4. spaCy model             python -m spacy download en_core_web_sm          ║
║                                                                              ║
║  GPU is used automatically by Ollama when NVIDIA CUDA drivers are present.  ║
║  No cloud API keys or internet connection required.                          ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import re
import sys
import json
import time
import unicodedata
import requests

# ── PyMuPDF ─────────────────────────────────────────────────────────────────
try:
    import fitz  # PyMuPDF
except ImportError:
    sys.exit("ERROR: PyMuPDF not found.  Run: pip install PyMuPDF")

# ── spaCy NLP (for deterministic keyword extraction) ────────────────────────
try:
    import spacy
except ImportError:
    sys.exit("ERROR: spaCy not found.  Run: pip install spacy")

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("INFO: spaCy model 'en_core_web_sm' not found — downloading now...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")


# ════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION  —  edit these variables to match your environment
# ════════════════════════════════════════════════════════════════════════════

# Folder that contains the source PDF(s)
KNOWLEDGE_DIR = "knowledge_source"

# Name of the target PDF inside KNOWLEDGE_DIR
# Change this to process a different book.
TARGET_PDF = "george-coulouris-distributed-systems-concepts-and-design-5th-edition.pdf"

# Output files
OUTPUT_FILE   = "knowledge.json"   # Final merged concept index
RAW_FILE      = "_raw_knowledge.json"  # Crash-safe intermediate checkpoint

# ── Ollama settings ──────────────────────────────────────────────────────────
OLLAMA_URL         = "http://localhost:11434"
OLLAMA_MODEL       = "llama3:8b"   # Fallback options: "mistral", "phi3"
OLLAMA_CONTEXT_SIZE = 8192         # Token context window (>=8 k required)
OLLAMA_TEMPERATURE  = 0.15         # Very low  → deterministic / factual
OLLAMA_NUM_PREDICT  = 4096         # Max output tokens per request
OLLAMA_TIMEOUT      = 180          # Seconds before a request is considered hung

# ── Chunking ─────────────────────────────────────────────────────────────────
# 12 000 chars ≈ 3 000 tokens; leaves ~5 000 tokens of headroom in an 8 k ctx.
# Increase to 14000 if you have a model with 16 k context.
CHUNK_SIZE = 12_000

# ── Keyword extraction ───────────────────────────────────────────────────────
MAX_KEYWORDS_PER_CONCEPT = 15  # Hard cap on spaCy-derived keywords


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — PDF TEXT EXTRACTION
# ════════════════════════════════════════════════════════════════════════════

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extracts all text from a PDF using PyMuPDF, page by page.

    • Handles PDFs with hundreds/thousands of pages safely.
    • Normalises Unicode so downstream NLP doesn't choke on fancy quotes etc.
    • Prints progress every 100 pages.

    Returns the full text as a single string (empty string on failure).
    """
    full_text_parts = []

    try:
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        print(f"    PDF opened: {total_pages} pages detected")

        for page_num, page in enumerate(doc, start=1):
            raw = page.get_text("text")          # plain text, layout-aware
            # Normalise unicode (NFKD → ASCII-compatible where possible)
            raw = unicodedata.normalize("NFKC", raw)
            full_text_parts.append(raw)

            if page_num % 100 == 0:
                pct = page_num / total_pages * 100
                print(f"    Extracted {page_num:>4}/{total_pages} pages  ({pct:.1f}%)",
                      flush=True)

        doc.close()
        print(f"    ✓ Extraction complete — {total_pages} pages", flush=True)

    except Exception as exc:
        print(f"  ERROR reading PDF '{pdf_path}': {exc}")

    return "\n".join(full_text_parts)


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — SMART CHUNKING (sentence-boundary aware)
# ════════════════════════════════════════════════════════════════════════════

def smart_chunk_text(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """
    Splits *text* into chunks of at most *chunk_size* characters.

    Algorithm
    ─────────
    For each candidate end-position we look back up to 600 characters for:
      1. A paragraph break (double newline)  — strongest preference
      2. A sentence-ending period followed by a space
      3. Any newline

    This avoids cutting a concept definition in the middle of a sentence and
    makes each chunk more semantically coherent for the LLM.
    """
    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            # Search the last 600 characters of the candidate chunk
            look_back = text[max(0, end - 600): end]
            offset = max(0, end - 600)

            # Priority 1: paragraph boundary
            para_break = look_back.rfind("\n\n")
            # Priority 2: sentence boundary
            sent_break = look_back.rfind(". ")
            # Priority 3: any newline
            line_break = look_back.rfind("\n")

            best = para_break if para_break > 0 else (
                   sent_break  if sent_break  > 0 else line_break)

            if best > 0:
                end = offset + best + 1  # include the break character

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end

    return chunks


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — OLLAMA LOCAL LLM INFERENCE
# ════════════════════════════════════════════════════════════════════════════

def check_ollama_ready() -> bool:
    """
    Verifies that Ollama is running and the configured model is available.

    GPU usage is determined automatically by Ollama based on your CUDA
    installation — no extra flags needed.
    """
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    except requests.ConnectionError:
        print("  ✗ Cannot reach Ollama at http://localhost:11434")
        print("    → Start Ollama:  ollama serve")
        return False
    except Exception as exc:
        print(f"  ✗ Unexpected error checking Ollama: {exc}")
        return False

    if resp.status_code != 200:
        print(f"  ✗ Ollama responded with HTTP {resp.status_code}")
        return False

    available = [m["name"] for m in resp.json().get("models", [])]

    # Accept matches with or without ":latest" tag
    found = any(OLLAMA_MODEL in m for m in available)
    if found:
        print(f"  ✓ Ollama running  ·  model '{OLLAMA_MODEL}' ready")
        return True

    # Model not found — offer useful diagnostics
    print(f"  ✗ Model '{OLLAMA_MODEL}' not found in Ollama.")
    if available:
        print(f"    Available models: {', '.join(available)}")
        print(f"    Update OLLAMA_MODEL at the top of this script, or run:")
    else:
        print(f"    No models pulled yet.  Run:")
    print(f"        ollama pull {OLLAMA_MODEL}")
    return False


def call_ollama(prompt: str, timeout: int = OLLAMA_TIMEOUT) -> str | None:
    """
    Sends *prompt* to Ollama's /api/generate endpoint (non-streaming).

    GPU acceleration: Ollama routes the request to CUDA automatically when
    a compatible GPU is detected — nothing extra needed in the API call.

    Returns the raw response string, or None on any failure.
    """
    payload = {
        "model":  OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature":   OLLAMA_TEMPERATURE,
            "num_ctx":       OLLAMA_CONTEXT_SIZE,
            "num_predict":   OLLAMA_NUM_PREDICT,
            "repeat_penalty": 1.1,   # discourage repetition
            "top_k": 40,
            "top_p": 0.9,
        }
    }

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json=payload,
            timeout=timeout
        )
        if response.status_code == 200:
            return response.json().get("response", "")
        else:
            print(f"\n    Ollama HTTP {response.status_code}: "
                  f"{response.text[:200]}")
            return None

    except requests.Timeout:
        print("\n    Ollama request timed out — model may still be loading.")
        return None
    except Exception as exc:
        print(f"\n    Ollama request failed: {exc}")
        return None


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — PROMPTING
# ════════════════════════════════════════════════════════════════════════════

def build_extraction_prompt(chunk_text: str) -> str:
    """
    Constructs a strong academic concept-extraction prompt.

    Design decisions:
    • System-level framing tells the model its precise role.
    • Strict prohibition list prevents the model from returning noise
      (page numbers, figure captions, examples, narration).
    • Output format is spelled out token-by-token so even smaller models
      (Mistral, Phi-3) can follow it reliably.
    • A one-shot example (very short) inside the prompt improves
      structural adherence without consuming too much context.
    """
    return (
        "You are a senior computer-science professor and textbook knowledge engineer.\n"
        "Extract ALL canonical, reusable technical concepts from the text below.\n"
        "\n"
        "EXTRACTION RULES (follow exactly):\n"
        "1. Extract: definitions, theories, algorithms, protocols, data structures,\n"
        "   architectures, formal models, mathematical properties.\n"
        "2. DO NOT extract: chapter/section headings, page numbers, figure/table\n"
        "   captions, real-world examples, author names, or general narration.\n"
        "3. Each concept_name must be a canonical CS term (e.g. 'Lamport Clock',\n"
        "   'Two-Phase Commit', 'CAP Theorem') — not a sentence or vague phrase.\n"
        "4. summary: exactly 2–3 sentences, textbook-grade, no fluff.\n"
        "5. key_points: 3–6 precise bullet points. Each point is one factual claim.\n"
        "6. formulas: copy VERBATIM any mathematical notation or pseudo-code from\n"
        "   the text. Use empty list [] if none present.\n"
        "7. If the text contains NO extractable concepts, return: {\"topics\": []}\n"
        "\n"
        "CRITICAL OUTPUT RULE:\n"
        "Output ONLY a single valid JSON object. No markdown fences, no explanation,\n"
        "no preamble, no trailing text after the closing brace.\n"
        "\n"
        "REQUIRED JSON SCHEMA:\n"
        "{\"topics\": [{\"concept_name\": \"...\", \"summary\": \"...\","
        " \"key_points\": [\"...\"], \"formulas\": [\"...\"]}]}\n"
        "\n"
        "TEXT TO PROCESS:\n"
        "---\n"
        f"{chunk_text}\n"
        "---\n"
        "\n"
        "JSON OUTPUT:"
    )


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — JSON ROBUSTNESS  (parse + auto-repair LLM output)
# ════════════════════════════════════════════════════════════════════════════

def _fix_common_json_errors(text: str) -> str:
    """
    Applies lightweight heuristic repairs to near-valid JSON strings.

    Fixes applied (in order):
    1. Remove trailing commas before } or ]
    2. Replace Python-style True/False/None with JSON equivalents
    3. Strip non-printable control characters (except \\n \\t)
    """
    # Trailing commas
    text = re.sub(r",\s*([}\]])", r"\1", text)
    # Python literals
    text = re.sub(r"\bTrue\b",  "true",  text)
    text = re.sub(r"\bFalse\b", "false", text)
    text = re.sub(r"\bNone\b",  "null",  text)
    # Control characters
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    return text


def robust_parse_json(raw_text: str) -> dict | None:
    """
    Parses JSON from LLM output using a cascade of increasingly lenient
    strategies, ending with a best-effort extraction when all else fails.

    Returns a dict with a 'topics' key on success, or None on total failure.
    """
    if not raw_text or not raw_text.strip():
        return None

    text = raw_text.strip()

    # ── Strategy 1: parse as-is ───────────────────────────────────────────
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # ── Strategy 2: strip markdown fences  ```json … ``` ─────────────────
    md = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if md:
        try:
            return json.loads(md.group(1).strip())
        except json.JSONDecodeError:
            pass

    # ── Strategy 3: grab the first {...} block ────────────────────────────
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        candidate = brace.group(0)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

        # ── Strategy 4: fix common errors then retry ──────────────────────
        fixed = _fix_common_json_errors(candidate)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            pass

    # ── Strategy 5: try a bare [ … ] array ───────────────────────────────
    bracket = re.search(r"\[.*\]", text, re.DOTALL)
    if bracket:
        candidate = bracket.group(0)
        try:
            data = json.loads(candidate)
            if isinstance(data, list):
                return {"topics": data}
        except json.JSONDecodeError:
            fixed = _fix_common_json_errors(candidate)
            try:
                data = json.loads(fixed)
                if isinstance(data, list):
                    return {"topics": data}
            except json.JSONDecodeError:
                pass

    # ── Strategy 6: regex-mine individual concept blocks ─────────────────
    # Some models emit one JSON object per concept instead of a list.
    concept_blocks = re.findall(r'\{[^{}]*"concept_name"[^{}]*\}', text, re.DOTALL)
    if concept_blocks:
        recovered = []
        for block in concept_blocks:
            try:
                obj = json.loads(_fix_common_json_errors(block))
                if isinstance(obj, dict) and obj.get("concept_name"):
                    recovered.append(obj)
            except json.JSONDecodeError:
                pass
        if recovered:
            return {"topics": recovered}

    return None


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — NLP KEYWORD EXTRACTION  (spaCy, no LLM, deterministic)
# ════════════════════════════════════════════════════════════════════════════

# spaCy pipeline is expensive — disable components we don't need
_NLP_PIPE = nlp.select_pipes(enable=["tok2vec", "tagger", "parser",
                                      "attribute_ruler", "lemmatizer"])

# Terms too generic to be useful keywords
_STOPWORDS_EXTRA = {
    "system", "systems", "use", "used", "using", "provides", "provide",
    "example", "examples", "figure", "chapter", "section", "page",
    "approach", "way", "need", "needs", "type", "types", "case",
    "set", "sets", "number", "value", "values", "result", "results",
}


def extract_keywords_from_points(
        key_points: list[str],
        concept_name: str = ""
) -> list[str]:
    """
    Generates up to MAX_KEYWORDS_PER_CONCEPT keywords from *key_points*
    and the *concept_name* using spaCy NLP.

    Strategy (in order of priority):
    1. Noun chunks  (multi-word noun phrases — highest information density)
    2. Individual nouns, proper nouns, adjectives

    Filters: stopwords, extra stop-list, numeric-only, length < 3 chars.
    Output: sorted, deduplicated list.
    """
    combined = concept_name.strip() + ". " + ". ".join(key_points)
    doc = nlp(combined)
    keywords: set[str] = set()

    # Priority 1: noun chunks
    for chunk in doc.noun_chunks:
        phrase = chunk.lemma_.lower().strip()
        # Reject if all tokens are stop-words or whole phrase is blacklisted
        if (len(phrase) > 3
                and not all(tok.is_stop for tok in chunk)
                and phrase not in _STOPWORDS_EXTRA):
            keywords.add(phrase)

    # Priority 2: individual content words
    for tok in doc:
        if (tok.pos_ in ("NOUN", "PROPN", "ADJ")
                and not tok.is_stop
                and len(tok.lemma_) > 2
                and tok.lemma_.lower() not in _STOPWORDS_EXTRA
                and not tok.lemma_.isnumeric()):
            keywords.add(tok.lemma_.lower())

    # Remove purely numeric or single-letter tokens
    keywords = {kw for kw in keywords if not kw.isnumeric() and len(kw) > 2}

    return sorted(keywords)[:MAX_KEYWORDS_PER_CONCEPT]


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — CONCEPT MERGING & DEDUPLICATION
# ════════════════════════════════════════════════════════════════════════════

def _normalise_name(name: str) -> str:
    """
    Returns a canonical form of a concept name for deduplication.
    Lowercased, stripped, collapsed whitespace.
    """
    return re.sub(r"\s+", " ", name.strip().lower())


def flatten_to_concept_index(raw_data: dict) -> dict:
    """
    Converts the raw per-chunk LLM output (stored in raw_data) into a
    deduplicated, concept-centric knowledge index.

    Merge strategy:
    • key_points  : union (order-preserving, case-insensitive dedup)
    • formulas    : union (exact-match dedup)
    • summary     : keep the longest (most informative)
    • keywords    : regenerated from merged key_points using spaCy
    """
    # The raw data maps: { "pdf_name": [topic_dict, ...], "_processed_chunks": N }
    # Collect ALL topic dicts across all PDF keys
    all_topics: list[dict] = []
    for key, value in raw_data.items():
        if key.startswith("_"):
            continue
        if isinstance(value, list):
            all_topics.extend(value)

    # Build concept index keyed by normalised concept name
    concept_index: dict[str, dict] = {}
    canonical_map: dict[str, str] = {}   # normalised → original casing

    for topic in all_topics:
        raw_name = topic.get("concept_name", "").strip()
        if not raw_name:
            continue

        norm = _normalise_name(raw_name)
        summary    = topic.get("summary", "").strip()
        key_points = [kp.strip() for kp in topic.get("key_points", []) if kp.strip()]
        formulas   = [f.strip()  for f  in topic.get("formulas",   []) if f.strip()]

        if norm in concept_index:
            existing = concept_index[norm]

            # Merge key_points (preserve order, dedup case-insensitively)
            seen_kp = {kp.lower() for kp in existing["key_points"]}
            for kp in key_points:
                if kp.lower() not in seen_kp:
                    existing["key_points"].append(kp)
                    seen_kp.add(kp.lower())

            # Merge formulas (exact dedup)
            seen_f = set(existing["formulas"])
            for f in formulas:
                if f not in seen_f:
                    existing["formulas"].append(f)
                    seen_f.add(f)

            # Keep the longest (more detailed) summary
            if len(summary) > len(existing["summary"]):
                existing["summary"] = summary

        else:
            concept_index[norm] = {
                "concept_name": raw_name,   # preserve original casing
                "summary":      summary,
                "key_points":   key_points,
                "formulas":     formulas,
            }
            canonical_map[norm] = raw_name

    # Generate NLP keywords for every merged concept
    print(f"    Generating NLP keywords for {len(concept_index)} concepts...",
          flush=True)
    final_index: dict[str, dict] = {}

    for norm, data in concept_index.items():
        name = data["concept_name"]
        data["keywords"] = extract_keywords_from_points(
            data["key_points"], name
        )
        # Output keyed by original concept name (not normalised form)
        final_index[name] = {
            "summary":    data["summary"],
            "key_points": data["key_points"],
            "formulas":   data["formulas"],
            "keywords":   data["keywords"],
        }

    return final_index


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — PROGRESS & TIME UTILITIES
# ════════════════════════════════════════════════════════════════════════════

def _fmt_duration(seconds: float) -> str:
    """Formats seconds into a human-readable 'Xh Ym Zs' string."""
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {sec}s"
    if m:
        return f"{m}m {sec}s"
    return f"{sec}s"


def _eta_string(chunk_times: list[float], chunks_remaining: int) -> str:
    """Returns ' | ETA: Xm Ys' based on a rolling average of recent chunks."""
    if not chunk_times:
        return ""
    # Rolling average of the last 10 chunks for better accuracy
    recent = chunk_times[-10:]
    avg = sum(recent) / len(recent)
    eta = avg * chunks_remaining
    return f" | ETA {_fmt_duration(eta)}"


# ════════════════════════════════════════════════════════════════════════════
#  SECTION 9 — MAIN INDUCTION PIPELINE
# ════════════════════════════════════════════════════════════════════════════

def induce_concepts() -> None:
    """
    Full end-to-end knowledge induction pipeline.

    Execution flow
    ──────────────
    1.  Verify PDF exists in KNOWLEDGE_DIR
    2.  Verify Ollama is running with the configured model
    3.  Load existing checkpoint (crash-safe resume)
    4.  Extract text from PDF (PyMuPDF)
    5.  Split into sentence-boundary-aware chunks
    6.  For each unprocessed chunk:
          a. Build extraction prompt
          b. Call Ollama (up to 3 retries)
          c. Parse and validate JSON response
          d. Save checkpoint immediately (crash-safe)
    7.  Merge all concepts (dedup + NLP keywords)
    8.  Write final knowledge.json
    """
    banner = "═" * 68
    print(banner)
    print("  Knowledge Induction Pipeline  —  Offline · Ollama · GPU-ready")
    print(f"  Model     : {OLLAMA_MODEL}")
    print(f"  Context   : {OLLAMA_CONTEXT_SIZE} tokens")
    print(f"  Chunk size: {CHUNK_SIZE:,} characters")
    print(f"  Output    : {OUTPUT_FILE}")
    print(banner)

    # ── 1. Verify PDF ────────────────────────────────────────────────────────
    pdf_path = os.path.join(KNOWLEDGE_DIR, TARGET_PDF)
    if not os.path.exists(pdf_path):
        print(f"\n  ERROR: PDF not found at: {pdf_path}")
        print(f"\n  Place '{TARGET_PDF}' inside the '{KNOWLEDGE_DIR}/' folder,")
        print("  or update the TARGET_PDF constant at the top of this script.")
        return

    # ── 2. Verify Ollama ─────────────────────────────────────────────────────
    print("\n[Step 1/5] Checking Ollama status...")
    if not check_ollama_ready():
        print("\n  ── Quick-start guide ──────────────────────────────────────")
        print("  1. Install Ollama:  https://ollama.com/download")
        print(f"  2. Pull model:      ollama pull {OLLAMA_MODEL}")
        print("  3. Start server:    ollama serve")
        print("  ──────────────────────────────────────────────────────────")
        return

    # ── 3. Load checkpoint ──────────────────────────────────────────────────
    print("\n[Step 2/5] Loading checkpoint...")
    raw_data: dict = {}
    if os.path.exists(RAW_FILE):
        try:
            with open(RAW_FILE, "r", encoding="utf-8") as fh:
                raw_data = json.load(fh)
            processed_chunks = raw_data.get("_processed_chunks", 0)
            print(f"  ✓ Checkpoint found — {processed_chunks} chunks already done")
        except Exception as exc:
            print(f"  WARNING: Could not load checkpoint ({exc}) — starting fresh")
            raw_data = {}
            processed_chunks = 0
    else:
        processed_chunks = 0
        print("  — No checkpoint found, starting from scratch")

    # ── 4. Extract text ──────────────────────────────────────────────────────
    print(f"\n[Step 3/5] Extracting text from '{TARGET_PDF}'...")
    full_text = extract_text_from_pdf(pdf_path)
    if not full_text.strip():
        print("  ERROR: No text extracted from PDF (may be a scanned/image PDF).")
        print("  Consider running OCR preprocessing first (e.g., ocrmypdf).")
        return
    print(f"  ✓ {len(full_text):,} characters extracted")

    # ── 5. Chunking ──────────────────────────────────────────────────────────
    print(f"\n[Step 4/5] Chunking text...")
    chunks = smart_chunk_text(full_text, CHUNK_SIZE)
    total_chunks = len(chunks)
    print(f"  ✓ {total_chunks} chunks created (~{CHUNK_SIZE:,} chars each)")

    # ── Already fully processed? ─────────────────────────────────────────────
    if processed_chunks >= total_chunks:
        print(f"\n  All {total_chunks} chunks already processed — skipping LLM phase.")
    else:
        # ── 6. LLM inference loop ────────────────────────────────────────────
        print(f"\n[Step 5/5] Running LLM extraction on chunks...\n")
        if processed_chunks > 0:
            print(f"  ► Resuming from chunk {processed_chunks + 1}/{total_chunks}\n")

        all_topics: list[dict] = raw_data.get(TARGET_PDF, [])
        chunk_times: list[float] = []
        pipeline_start = time.time()
        total_concepts_this_run = 0
        total_skipped = 0

        for idx in range(processed_chunks, total_chunks):
            chunk_text  = chunks[idx]
            chunk_start = time.time()
            remaining   = total_chunks - idx
            eta         = _eta_string(chunk_times, remaining)

            print(f"  Chunk {idx + 1:>4}/{total_chunks}{eta} ...",
                  end=" ", flush=True)

            # ── Build prompt ─────────────────────────────────────────────────
            prompt  = build_extraction_prompt(chunk_text)
            success = False

            for attempt in range(1, 4):  # up to 3 attempts
                raw_output = call_ollama(prompt)

                if raw_output:
                    parsed = robust_parse_json(raw_output)
                    if parsed and "topics" in parsed:
                        raw_topics = parsed["topics"]

                        # Validate and sanitise each extracted topic
                        valid: list[dict] = []
                        for t in raw_topics:
                            if not isinstance(t, dict):
                                continue
                            name = str(t.get("concept_name", "")).strip()
                            if not name or len(name) < 3:
                                continue  # skip nameless or trivially short items
                            valid.append({
                                "concept_name": name,
                                "summary":      str(t.get("summary",   "")).strip(),
                                "key_points":   [str(kp).strip()
                                                 for kp in t.get("key_points", [])
                                                 if str(kp).strip()],
                                "formulas":     [str(f).strip()
                                                 for f  in t.get("formulas",   [])
                                                 if str(f).strip()],
                            })

                        all_topics.extend(valid)
                        total_concepts_this_run += len(valid)
                        print(f"→ {len(valid):>3} concepts", flush=True)
                        success = True
                        break

                    else:
                        # Bad JSON — retry with a short pause
                        print(f"(bad JSON, attempt {attempt}/3)...",
                              end=" ", flush=True)
                else:
                    # No response — retry
                    print(f"(no response, attempt {attempt}/3)...",
                          end=" ", flush=True)

                time.sleep(3)   # brief pause before retry

            if not success:
                total_skipped += 1
                print("→ SKIPPED", flush=True)

            # ── Track timing ──────────────────────────────────────────────────
            chunk_elapsed = time.time() - chunk_start
            chunk_times.append(chunk_elapsed)

            # ── Crash-safe checkpoint save after EVERY chunk ──────────────────
            raw_data[TARGET_PDF]            = all_topics
            raw_data["_processed_chunks"]   = idx + 1
            raw_data["_total_chunks"]       = total_chunks
            raw_data["_last_chunk_idx"]     = idx
            raw_data["_avg_chunk_time_sec"] = (sum(chunk_times) / len(chunk_times))

            with open(RAW_FILE, "w", encoding="utf-8") as fh:
                json.dump(raw_data, fh, indent=2, ensure_ascii=False)

        # ── Pipeline summary ──────────────────────────────────────────────────
        elapsed = time.time() - pipeline_start
        print(f"\n  {'─' * 50}")
        print(f"  LLM phase complete in {_fmt_duration(elapsed)}")
        print(f"  Concepts extracted this run : {total_concepts_this_run}")
        print(f"  Chunks skipped              : {total_skipped}/{total_chunks}")
        print(f"  Raw checkpoint saved to     : {RAW_FILE}")

    # ── 7. Merge and deduplicate ─────────────────────────────────────────────
    print(f"\n[Final] Merging and deduplicating concepts...")

    # Reload the latest checkpoint to get all topics (including prior runs)
    try:
        with open(RAW_FILE, "r", encoding="utf-8") as fh:
            raw_data = json.load(fh)
    except Exception as exc:
        print(f"  WARNING: Could not reload checkpoint ({exc}); using in-memory data")

    all_raw = raw_data.get(TARGET_PDF, [])
    print(f"  Raw concept entries (total, with duplicates): {len(all_raw)}")
    concept_index = flatten_to_concept_index(raw_data)

    # ── 8. Write final output ────────────────────────────────────────────────
    with open(OUTPUT_FILE, "w", encoding="utf-8") as fh:
        json.dump(concept_index, fh, indent=2, ensure_ascii=False)

    print(f"\n{'═' * 68}")
    print(f"  ✓ DONE!  {len(concept_index)} unique concepts  →  {OUTPUT_FILE}")
    print(f"{'═' * 68}")
    print()

    # Quick stats
    kp_total    = sum(len(v["key_points"]) for v in concept_index.values())
    form_total  = sum(len(v["formulas"])   for v in concept_index.values())
    kw_total    = sum(len(v["keywords"])   for v in concept_index.values())
    print(f"  Knowledge base stats:")
    print(f"    Unique concepts   : {len(concept_index)}")
    print(f"    Total key points  : {kp_total}")
    print(f"    Total formulas    : {form_total}")
    print(f"    Total keywords    : {kw_total}")
    print(f"    Avg keys/concept  : {kw_total / max(1, len(concept_index)):.1f}")
    print()


# ════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    induce_concepts()