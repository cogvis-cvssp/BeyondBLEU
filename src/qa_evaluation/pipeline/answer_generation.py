from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from teacher_primitives import build_answer_input, parse_choice  # type: ignore[import-not-found]
from progress_logging import pmap  # type: ignore[import-not-found]


# Abort a run rather than silently score every pair 0/N when the backend is
# systematically failing (e.g. the vLLM server restarts or runs out of memory mid-phase).
# A swallowed per-call error is indistinguishable from a genuine wrong answer, so a dead
# backend would otherwise finalize a whole language as qa=0. This guard trips only on
# wholesale failure, not the occasional bad call.
MAX_ANSWER_ERROR_RATE = 0.75


class AnswerBackendError(RuntimeError):
    """Raised when too large a fraction of answering calls errored (dead/flaky backend)."""


def answer_bank(cache, model: str, answer_prompt: str, n_options: int, bank: List[Dict],
                seg_by_id: Dict[str, Dict], candidates: List[str],
                concurrency: int, desc: str = "answer",
                max_error_rate: float = MAX_ANSWER_ERROR_RATE) -> Dict[Tuple[str, str], int]:
    """Answer each question against each candidate passage.

    Raises AnswerBackendError if more than `max_error_rate` of the answering calls
    raised (a wholesale backend failure), so the caller does not finalize the data as
    an all-zero column. Legitimate skips (candidate missing from a segment) and
    unparseable outputs are NOT counted as errors."""
    tasks = [(q, c) for q in bank for c in candidates]

    def work(task) -> Tuple[str, str, Optional[int], bool]:
        q, c = task
        seg = seg_by_id[q["seg_id"]]
        if c not in seg:
            return q["qid"], c, None, False
        passage = seg[c]
        user = build_answer_input(passage, q["question"], q["options"])
        try:
            raw = cache.call("wmt_answer", model, answer_prompt, user)
            chosen = parse_choice(raw, n_options)
        except Exception:  # noqa: BLE001
            return q["qid"], c, None, True
        return q["qid"], c, chosen, False

    quads = pmap(work, tasks, concurrency, desc)
    out: Dict[Tuple[str, str], int] = {}
    attempted = errored = 0
    for t in quads:
        if t is None:
            continue
        qid, c, chosen, err = t
        out[(qid, c)] = chosen
        attempted += 1
        errored += err
    if attempted and errored / attempted > max_error_rate:
        raise AnswerBackendError(
            f"{desc}: {errored}/{attempted} answering calls failed "
            f"({errored / attempted:.0%} > {max_error_rate:.0%}); backend likely "
            f"down/flaky. Not finalizing (would score every pair 0/N); re-run once the "
            f"backend is healthy.")
    return out
