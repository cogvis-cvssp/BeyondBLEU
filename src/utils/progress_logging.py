"""Thread-pool map with progress reporting: a tqdm bar on a TTY, periodic log lines
otherwise (so long LLM runs leave a readable trace in a log file)."""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, List, Optional

try:
    from tqdm import tqdm
    _HAVE_TQDM = True
except ImportError:
    _HAVE_TQDM = False


PROGRESS_SECS = 10.0  # when not a TTY, emit a progress line at most this often


def pmap(fn: Callable, items: List, concurrency: int, desc: str,
         extra: Optional[Callable[[List], str]] = None) -> List:
    """Run fn over items concurrently, preserving input order with progress logs."""
    total = len(items)
    results: List = [None] * total
    if total == 0:
        return results

    t0 = time.time()
    tty = sys.stderr.isatty()
    bar = tqdm(total=total, desc=desc, unit="it", dynamic_ncols=True) if (tty and _HAVE_TQDM) else None
    done = 0
    last = t0
    print(f"    {desc}: 0/{total} ...", flush=True)

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                results[i] = fut.result()
            except Exception as e:  # noqa: BLE001
                results[i] = None
                print(f"    {desc}: item {i} failed: {e}", flush=True)
            done += 1

            if bar is not None:
                bar.update(1)
                continue

            now = time.time()
            if done == total or now - last >= PROGRESS_SECS:
                last = now
                elapsed = now - t0
                rate = done / elapsed if elapsed > 0 else 0.0
                eta = (total - done) / rate if rate > 0 else 0.0
                suffix = f"  {extra(results)}" if extra else ""
                print(
                    f"    {desc}: {done}/{total} ({done/total*100:4.0f}%)  "
                    f"{elapsed:5.0f}s elapsed, ~{eta:4.0f}s left  ({rate:.1f} it/s){suffix}",
                    flush=True,
                )

    if bar is not None:
        bar.close()
    return results
