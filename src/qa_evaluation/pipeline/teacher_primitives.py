from __future__ import annotations

# -----------------------------------------------------------------------------
# teacher_primitives.py: low-level LLM primitives for the QA metric.
#
# The chat client, the JSONL response cache, output parsing, MCQ construction and the
# distractor validator. The LLM is a LOCAL vLLM OpenAI-compatible server
# (BEYONDBLEU_VLLM_URL, default :8000; see src/server/serve_qwen.sh).
#
# NOTE: VLLM_REASONING_EFFORT is a MUTABLE module global. Entry-point scripts set
# `teacher_primitives.VLLM_REASONING_EFFORT = <effort>` (imported as `B`), and both
# call_vllm() and LLMCache read it, so all of them must live in this one module.
# -----------------------------------------------------------------------------

import hashlib
import json
import os
import random
import re
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

# ---------------------------------------------------------------------------
# Constants (backend URLs, token budgets, retry policy, reasoning effort)
# ---------------------------------------------------------------------------

# OpenAI-compatible LLM endpoint; set BEYONDBLEU_VLLM_URL in site.env to move it.
VLLM_BASE_URL = os.environ.get("BEYONDBLEU_VLLM_URL") or "http://localhost:8000"

TEMPERATURE = 0.0
MAX_OUTPUT_TOKENS = 1024          # answerer/leak budget (digit answer; short thinking)
GEN_MAX_TOKENS = 8192            # generation calls: room for a long JSON reply
MAX_RETRIES = 3
BASE_BACKOFF_SECONDS = 1.0

VLLM_REASONING_EFFORT = "low"   # sent as `reasoning_effort` and part of the cache key;
                                  # "" omits it. Every released bank was built with "low".


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_seed(*parts: str) -> int:
    """Deterministic seed across processes (unlike builtin hash() on strings)."""
    h = hashlib.sha256("␟".join(parts).encode("utf-8")).hexdigest()
    return int(h[:16], 16)


def strip_code_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def parse_choice(text: str, n_options: int) -> Optional[int]:
    """Extract the chosen option index in [0, n_options) from model output.

    A model that reasons before answering concludes with the answer, so prefer the LAST in-range
    standalone digit; fall back to the last in-range digit anywhere.
    """
    if not isinstance(text, str):
        return None
    hi = n_options - 1
    pat_word = re.compile(rf"\b([0-{hi}])\b")
    pat_any = re.compile(rf"([0-{hi}])")
    matches = pat_word.findall(text)
    if not matches:
        matches = pat_any.findall(text)
    return int(matches[-1]) if matches else None


def extract_json(text: str):
    """Extract the first balanced JSON array/object from LLM output."""
    text = re.sub(r"```(?:json)?\s*", "", text).strip().strip("`")
    for start, end in [("{", "}"), ("[", "]")]:
        i = text.find(start)
        if i < 0:
            continue
        depth = 0
        for j, c in enumerate(text[i:], i):
            if c == start:
                depth += 1
            elif c == end:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[i:j + 1])
                    except json.JSONDecodeError:
                        break
    return None


def is_retryable_error(e: Exception) -> bool:
    msg = str(e).lower()
    signals = [
        "rate limit", "429", "timeout", "timed out", "temporarily unavailable",
        "server error", "500", "502", "503", "504", "connection reset",
        "connection aborted", "connection error", "overloaded", "too many requests",
    ]
    return any(s in msg for s in signals)


def norm(s: Any) -> str:
    return " ".join(str(s).strip().lower().split())


# ---------------------------------------------------------------------------
# vLLM/OpenAI-compatible chat client + JSONL LLM cache
# ---------------------------------------------------------------------------

def call_vllm(url: str, model: str, system: str, user: str,
              max_tokens: int = MAX_OUTPUT_TOKENS, temperature: Optional[float] = None) -> str:
    """Call a vLLM/SGLang OpenAI-compatible /v1/chat/completions endpoint and return the
    content string. Sends `reasoning_effort` when VLLM_REASONING_EFFORT is set."""
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": TEMPERATURE if temperature is None else temperature,
        "max_tokens": max_tokens,
    }
    if VLLM_REASONING_EFFORT:
        body["reasoning_effort"] = VLLM_REASONING_EFFORT
    last_exc: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=600)
            r.raise_for_status()
            data = r.json()
            choice = (data.get("choices") or [{}])[0]
            return ((choice.get("message") or {}).get("content") or "").strip()
        except Exception as e:  # noqa: BLE001
            last_exc = e
            if attempt < MAX_RETRIES and is_retryable_error(e):
                time.sleep(BASE_BACKOFF_SECONDS * (2 ** (attempt - 1)) + random.uniform(0, 0.25))
                continue
            raise
    raise RuntimeError(f"Unexpected failure after retries: {last_exc}")


class LLMCache:
    """Thread-safe append-only JSONL cache of raw LLM responses.

    The key is a SHA-256 over (backend, call_type, model, system-prompt hash, user input,
    max_tokens, reasoning effort, temperature), so a rerun with the same settings is a
    pure cache hit and an interrupted run resumes where it stopped. A cached response is
    what the server returned the first time, not a guarantee that it would return the
    same again: the second question-generation pass is sampled at temperature 0.9, and
    vLLM is not bit-deterministic even at 0. Deleting the cache therefore regenerates a
    different (statistically equivalent) bank.
    """

    def __init__(self, path: Path, url: str, backend: str = "vllm"):
        self._lock = threading.Lock()
        self._cache: Dict[str, str] = {}
        self._url = url
        self._backend = backend  # always "vllm" in practice; part of the cache key
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        self._cache[rec["key"]] = rec["result"]
                    except (json.JSONDecodeError, KeyError):
                        continue
        self._fh = open(path, "a", encoding="utf-8")
        self.hits = 0
        self.misses = 0
        self.tally: Counter = Counter()  # logical calls per call_type (hit or miss)

    def __len__(self) -> int:
        return len(self._cache)

    def call(self, call_type: str, model: str, system: str, user: str,
             max_tokens: int = MAX_OUTPUT_TOKENS, temperature: Optional[float] = None) -> str:
        prompt_hash = sha256_text(system)
        eff = VLLM_REASONING_EFFORT if self._backend == "vllm" else ""
        tkey = "" if temperature is None else f"t{temperature}"
        key = sha256_text(json.dumps([self._backend, call_type, model, prompt_hash, user, max_tokens, eff, tkey],
                                     ensure_ascii=False))
        cached = self._cache.get(key)
        if cached is not None:
            with self._lock:
                self.hits += 1
                self.tally[call_type] += 1
            return cached
        raw = call_vllm(self._url, model, system, user, max_tokens, temperature=temperature)
        with self._lock:
            self._cache[key] = raw
            self._fh.write(json.dumps({"key": key, "result": raw}, ensure_ascii=False) + "\n")
            self._fh.flush()
            self.misses += 1
            self.tally[call_type] += 1
        return raw

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# MCQ construction
# ---------------------------------------------------------------------------

def shuffle_content(correct: str, distractors: List[str], seed: int) -> Tuple[List[str], int, List[int]]:
    """Shuffle [correct, *distractors] (5 items) into positions 0-4.

    Returns (shuffled_5, gold_index, order) where order[k] is the index into
    [correct, *distractors] that landed at position k.
    """
    base = [correct] + list(distractors)
    order = list(range(len(base)))
    random.Random(seed).shuffle(order)
    shuffled = [base[i] for i in order]
    return shuffled, order.index(0), order


def build_answer_input(passage: str, question: str, options6: List[str]) -> str:
    lines = ["PASSAGE:", passage.strip(), "", f"QUESTION: {question.strip()}", "Options:"]
    for i, opt in enumerate(options6):
        lines.append(f"{i}) {str(opt).strip()}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

# Function words stripped before comparing an option's CONTENT with the gold's. Kept local
# (unit_pipeline imports this module, so it cannot be imported from there) and deliberately
# wider than unit_pipeline.CLOSED_CLASS: here the job is to see through a preposition or
# article to the content underneath, not to decide what counts as an answer.
_OPTION_FUNC = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "einem", "einen",
    "im", "in", "am", "an", "auf", "bei", "mit", "von", "zu", "zum", "zur", "bis", "aus",
    "und", "oder", "es", "sich", "man", "ist", "sind", "war", "waren", "wird", "werden",
    "hat", "haben", "ganz", "nur", "the", "a", "an", "of", "in", "at", "on", "and", "or",
}

# Options where a preposition has fused to its noun ('imosten' for 'im osten'). The writer
# produces these occasionally, and they are a giveaway: a reader can pick the one well-formed
# option without reading the passage. Only the closed set of direction/region nouns the
# weather domain actually uses is listed, so an ordinary compound is never matched.
_FUSED_PREP = re.compile(
    r"\b(?:im|am|in|an|zu)(?:osten|westen|norden|sueden|süden|mitte|nordosten|nordwesten"
    r"|suedosten|südosten|suedwesten|südwesten|bergland|flachland)\b")


def _content_core(s: str) -> frozenset:
    """The content tokens of an option: everything that is not a function word."""
    return frozenset(t for t in re.findall(r"\w+", norm(s)) if t not in _OPTION_FUNC)


def valid_distractors(correct: str, distractors: Any) -> Tuple[bool, str]:
    """Validate a distractor set for one question.

    Beyond the structural checks, two content gates: a distractor must not be the gold
    answer with only its function words changed ('süden' against 'im süden'), and no option
    may carry a fused-preposition malformation. Checking these here is free; the LLM
    ambiguity gate would catch the synonym case too, but costs a call and can miss.
    """
    if not isinstance(distractors, list) or len(distractors) != 4:
        return False, "not_4_distractors"
    if any((not isinstance(d, str) or not d.strip()) for d in distractors):
        return False, "empty_distractor"
    n_corr = norm(correct)
    n_dist = [norm(d) for d in distractors]
    if n_corr in n_dist:
        return False, "correct_in_distractors"
    if len(set(n_dist)) != 4:
        return False, "duplicate_distractors"
    core_corr = _content_core(correct)
    for d in distractors:
        if _FUSED_PREP.search(norm(d)):
            return False, "malformed_option"
        core_d = _content_core(d)
        if core_d and core_corr and core_d == core_corr:
            return False, "synonym_of_correct"
    return True, "ok"
