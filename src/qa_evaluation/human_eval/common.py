from __future__ import annotations

# -----------------------------------------------------------------------------
# common.py: shared plumbing for the human-evaluation CLIs.
#
# Three things every stage needs and none should re-implement:
#   1. a keystroke prompt UI with back-navigation INSIDE an item (ask_series),
#   2. an annotation store that is atomic per response and resumes on re-run,
#   3. the small statistics the report prints (proportions with Wilson bounds,
#      Cohen's kappa, counter tables).
#
# Control commands are ':'-prefixed (:b :s :q :?) so they can never collide with
# a rubric key: the rubrics use bare letters (h/m/l, y/p/n, o/a/s/i, ...) and a
# bare 's' must stay available to mean "synonym of the key" in stage 3.
# -----------------------------------------------------------------------------

import json
import math
import os
import re
import sys
import textwrap
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# Paths come from bootstrap so this module can be imported from anywhere in the tree.
#
# The annotation packs and the annotations are not released; both live under the
# gitignored evaluation/human_eval/. Given local packs and annotations, these scripts
# rebuild only the two tables the paper prints (Tab. human_eval and Tab. human_answer,
# via src/experiments/human_eval/{human_eval_table,answer_table}.py); the tracked copies
# are in results/appendix/human_eval/tables/.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bootstrap  # noqa: E402

HERE = Path(__file__).resolve().parent
HUMAN_EVAL_DIR = bootstrap.REPO / "evaluation" / "human_eval"
PACKS_DIR = HUMAN_EVAL_DIR / "packs"
ANNOTATIONS_DIR = HUMAN_EVAL_DIR / "annotations"   # annotations + per-pack reports
TABLES_DIR = bootstrap.REPO / "results" / "appendix" / "human_eval" / "tables"

# Control sentinels returned by prompts / step functions.
BACK = "\x00BACK"
QUIT = "\x00QUIT"
SKIP = "\x00SKIP"
NA = "\x00NA"       # step not applicable: record nothing, and step over it on :b

WIDTH = 88


# ---------------------------------------------------------------------------
# terminal formatting
# ---------------------------------------------------------------------------

_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _COLOR else s


def bold(s: str) -> str:
    return _c("1", s)


def dim(s: str) -> str:
    return _c("2", s)


def cyan(s: str) -> str:
    return _c("36", s)


def yellow(s: str) -> str:
    return _c("33", s)


def green(s: str) -> str:
    return _c("32", s)


def red(s: str) -> str:
    return _c("31", s)


def rule(ch: str = "─") -> str:
    return dim(ch * WIDTH)


def wrap(text: str, indent: str = "") -> str:
    body = textwrap.fill(str(text).strip(), width=WIDTH - len(indent),
                         initial_indent=indent, subsequent_indent=indent)
    return body if body.strip() else indent + dim("(empty)")


# ---------------------------------------------------------------------------
# prompting
# ---------------------------------------------------------------------------

_HELP = (
    "  <   back one question, and re-ask it      >   skip this item (stays unanswered)\n"
    "      (< on the FIRST question of an item deletes the PREVIOUS item and re-asks it)\n"
    "  :q  save and quit                         :?  this help\n"
    "      (:b and :s are the long forms of < and >)"
)
_HELP_G = "  :g  rubric guidelines and worked examples for the hard cases"


class UI:
    """Rendering + prompting for one item. One instance per item shown."""

    def __init__(self, title: str, position: int, total: int, item_id: str,
                 guidelines: str = "", extra: str = ""):
        self.title = title
        self.position = position
        self.total = total
        self.item_id = item_id
        self.guidelines = guidelines
        # A stage-defined progress line. Item counts alone can mislead: stage 1's unit of
        # work is the reference but its DENOMINATORS are spans and words, so "9/190" says
        # nothing about how much evidence has accumulated.
        self.extra = extra

    # -- rendering ----------------------------------------------------------
    def header(self) -> None:
        print()
        print(rule("━"))
        print(f"{bold(self.title)}   {cyan(f'[{self.position}/{self.total}]')}   "
              f"{dim(self.item_id)}" + (f"   {cyan(self.extra)}" if self.extra else ""))
        print(rule("━"))

    def field(self, label: str, value: str, color: Callable[[str], str] = str) -> None:
        print(f"{dim(label + ':')} {color(str(value))}" if len(str(value)) + len(label) + 2 <= WIDTH
              else f"{dim(label + ':')}\n{wrap(color(str(value)), '  ')}")

    def block(self, label: str, value: str, gloss: Optional[str] = None) -> None:
        """Source text, with its literal English gloss under it when the pack has one."""
        print(f"\n{dim(label + ':')}")
        print(wrap(value, "  "))
        if gloss:
            print(dim(wrap(f"▸ {gloss}", "  ")))

    def options(self, options: Sequence[str], mark: Optional[int] = None,
                mark_label: str = "key", gloss: Optional[Sequence[str]] = None) -> None:
        """Print the six MCQ options 1-based, optionally marking one and glossing each.

        A gloss is a reading aid for an option in a script the annotator cannot read; it
        sits in a dim column beside the option so the original stays the thing judged."""
        print(f"\n{dim('Options:')}")
        pad = max((len(o) for o in options), default=0) if gloss else 0
        for i, opt in enumerate(options):
            tag = f"   {green('◄ ' + mark_label)}" if (mark is not None and i == mark) else ""
            g = (gloss[i] if gloss and i < len(gloss) else "") or ""
            body = f"{opt:<{pad}}   {dim('▸ ' + g)}" if g else opt
            print(f"  {bold(str(i + 1))}) {body}{tag}")

    def note(self, text: str) -> None:
        print(dim(wrap(text, "  ")))

    # -- prompting ----------------------------------------------------------
    def choice(self, question: str, options: Sequence[Tuple[str, str]],
               compact: bool = False) -> str:
        """One-keystroke choice. Returns the chosen key, or BACK/SKIP/QUIT.

        compact=True renders the legend as a wrapped single block rather than one
        line per option, for a long menu that would otherwise push the item off
        the screen on every judgement."""
        keys = [k for k, _ in options]
        print(f"\n{bold(question)}")
        if compact:
            rows: List[List[Tuple[str, str]]] = []
            cur, w = [], 0                      # widths measured on the plain text
            for k, label in options:
                n = len(k) + len(label) + 3
                if cur and w + n > WIDTH - 6:
                    rows.append(cur)
                    cur, w = [], 0
                cur.append((k, label))
                w += n
            rows.append(cur)
            for row in rows:
                print("   " + "  ".join(f"{yellow(k)} {label}" for k, label in row))
        else:
            for k, label in options:
                print(f"   {yellow(k)}  {label}")
        while True:
            raw = self._read(f"   [{'/'.join(keys)}] > ")
            if raw in (BACK, SKIP, QUIT):
                return raw
            if raw in keys:
                return raw
            print(red(f"   ? expected one of {', '.join(keys)} (or :b :s :q)"))

    def integer(self, question: str, lo: int, hi: int) -> object:
        print(f"\n{bold(question)}")
        while True:
            raw = self._read(f"   [{lo}-{hi}] > ")
            if raw in (BACK, SKIP, QUIT):
                return raw
            if raw.isdigit() and lo <= int(raw) <= hi:
                return int(raw)
            print(red(f"   ? expected a number between {lo} and {hi} (or :b :s :q)"))

    def select(self, question: str, n: int, hint: str = "") -> object:
        """Pick a SUBSET of an already-printed numbered list. Returns 0-based indices.

        The caller renders the list (it knows how to gloss its own items); this only
        reads the choice. An empty line means NONE, because on a working pipeline
        "nothing is wrong here" is the common answer and should be one keystroke;
        'a' selects all, for the rare item where everything is."""
        print(f"\n{bold(question)}")
        print(dim(f"   {hint}" if hint else
                  "   numbers, space or comma separated; empty = none; 'a' = all"))
        while True:
            raw = self._read(f"   [1-{n}] > ", allow_empty=True)
            if raw in (BACK, SKIP, QUIT):
                return raw
            if raw == "":
                return []
            if raw.lower() in ("a", "all"):
                return list(range(n))
            parts = [p for p in re.split(r"[,\s]+", raw.strip()) if p]
            if parts and all(p.isdigit() and 1 <= int(p) <= n for p in parts):
                return sorted({int(p) - 1 for p in parts})
            print(red(f"   ? expected numbers between 1 and {n}, "
                      f"an empty line for none, or 'a' for all (or :b :s :q)"))

    def lines(self, question: str, hint: str = "",
              prefill: Optional[Sequence[str]] = None) -> object:
        """Free-text list: one entry per line, empty line ends. '-' clears the list.

        `prefill` is shown and kept if the first line entered is empty, so stepping
        back into a list already typed does not mean typing it again."""
        print(f"\n{bold(question)}")
        if hint:
            print(dim(f"   {hint}"))
        if prefill:
            for i, p in enumerate(prefill, 1):
                print(dim(f"   {i}. {p}"))
            print(dim("   (empty line keeps the list above; '-' clears it and starts over)"))
        out: List[str] = []
        while True:
            raw = self._read(f"   {len(out) + 1}> ", allow_empty=True)
            if raw in (BACK, SKIP, QUIT):
                return raw
            if raw == "":
                return list(prefill) if (prefill and not out) else out
            if raw == "-":
                out, prefill = [], None
                print(dim("   (cleared)"))
                continue
            out.append(raw)

    def _read(self, prompt: str, allow_empty: bool = False) -> str:
        while True:
            try:
                raw = input(prompt).strip()
            except EOFError:
                print()
                return QUIT
            except KeyboardInterrupt:
                print()
                return QUIT
            # Single-key aliases for the two navigation commands. Non-alphabetic on
            # purpose: every letter a rubric might use is already spoken for somewhere
            # (a b e h i k l m n o p s t u w y across the six stages), and a bare 'q'
            # next to ':q' invites quitting by slip. Arrow keys are not offered because
            # readline consumes them for cursor movement before the program sees them,
            # and reading the terminal raw would break the prompts that take a typed
            # number list.
            if raw in ("<", ","):
                return BACK
            if raw == ">":
                return SKIP
            if raw.startswith(":"):
                cmd = raw[1:].lower()
                if cmd in ("b", "back"):
                    return BACK
                if cmd in ("s", "skip"):
                    return SKIP
                if cmd in ("q", "quit", "exit"):
                    return QUIT
                if cmd in ("g", "guide", "guidelines"):
                    print(self.guidelines or dim("   (no guidelines for this stage)"))
                    continue
                if cmd in ("?", "h", "help"):
                    print(dim(_HELP + ("\n" + _HELP_G if self.guidelines else "")))
                    continue
                print(red(f"   ? unknown command {raw!r}"))
                continue
            if raw == "" and not allow_empty:
                print(dim(_HELP))
                continue
            return raw.lower() if not allow_empty else raw


Step = Tuple[str, Callable[[UI, Dict], object]]


def ask_series(ui: UI, steps: Sequence[Step]) -> object:
    """Run steps in order, supporting :b within the item.

    Each step is (name, fn). fn(ui, answers) returns a value, or NA when the step
    does not apply given earlier answers (nothing is recorded and :b steps over
    it). :b on the first interactive step returns BACK for the caller to move to
    the previous ITEM. Returns the answers dict, or BACK/SKIP/QUIT.
    """
    answers: Dict[str, object] = {}
    i, direction = 0, +1
    while 0 <= i < len(steps):
        name, fn = steps[i]
        res = fn(ui, answers)
        if res is NA:
            answers.pop(name, None)
            i += direction                       # step over, keeping direction
            continue
        if res == QUIT:
            return QUIT
        if res == SKIP:
            return SKIP
        if res == BACK:
            i -= 1
            if i < 0:
                return BACK                      # back past the first step: previous ITEM
            answers.pop(steps[i][0], None)       # re-ask it; NA steps are stepped over above
            direction = -1
            continue
        answers[name] = res
        direction = +1
        i += 1
    # Walking backwards off the front (e.g. :b onto a leading print-only NA step)
    # means the caller should treat this as :b out of the ITEM, NOT as a finished
    # answer set, which would silently record a half-annotated item.
    return BACK if i < 0 else answers


# ---------------------------------------------------------------------------
# annotation store
# ---------------------------------------------------------------------------

class Store:
    """Per-(pack, stage, annotator) responses, saved atomically after every item."""

    def __init__(self, path: Path, stage: str, annotator: str, pack_id: str):
        self.path = path
        self.stage = stage
        self.annotator = annotator
        self.pack_id = pack_id
        self.responses: Dict[str, Dict] = {}
        self.meta = {"stage": stage, "annotator": annotator, "pack_id": pack_id,
                     "started": _now(), "updated": _now()}
        if path.exists():
            blob = json.loads(path.read_text(encoding="utf-8"))
            prior = blob.get("meta", {})
            if prior.get("pack_id") not in (None, pack_id):
                raise SystemExit(
                    f"{path} was annotated against pack {prior.get('pack_id')}, not {pack_id}. "
                    f"Move it aside or point --pack at the pack it belongs to.")
            self.meta.update(prior)
            self.responses = blob.get("responses", {})

    def __contains__(self, item_id: str) -> bool:
        return item_id in self.responses

    def put(self, item_id: str, payload: Dict) -> None:
        self.responses[item_id] = {**payload, "_ts": _now()}
        self.save()

    def save(self) -> None:
        self.meta["updated"] = _now()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"meta": self.meta, "responses": self.responses},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def store_path(pack_name: str, stage: str, annotator: str) -> Path:
    return ANNOTATIONS_DIR / pack_name / f"{stage}__{annotator}.json"


# ---------------------------------------------------------------------------
# the annotation loop
# ---------------------------------------------------------------------------

def run_annotation(title: str, stage: str, items: List[Dict], annotate_fn, store: Store,
                   only: Optional[List[str]] = None, guidelines: str = "",
                   progress_fn=None) -> None:
    """Walk items, calling annotate_fn(item, ui) for each unanswered one.

    annotate_fn returns a payload dict, or BACK/SKIP/QUIT. `only` forces a list of
    item_ids to be (re-)annotated even if already answered.
    """
    forced = set(only or [])
    todo = [it for it in items if it["item_id"] in forced] if forced else items
    if not todo:
        print(yellow(f"{title}: no items match."))
        return
    done_before = sum(1 for it in items if it["item_id"] in store)
    print(f"\n{bold(title)}: {len(items)} items, {done_before} already answered.")
    print(dim(_HELP + ("\n" + _HELP_G if guidelines else "")))

    pos_by_id = {it["item_id"]: n for n, it in enumerate(items, 1)}
    i = 0
    while i < len(todo):
        item = todo[i]
        if item["item_id"] in store and item["item_id"] not in forced:
            i += 1
            continue
        extra = progress_fn(items, store.responses) if progress_fn else ""
        ui = UI(title, pos_by_id[item["item_id"]], len(items), item["item_id"], guidelines,
                extra)
        t0 = time.time()
        res = annotate_fn(item, ui)
        if res == QUIT:
            print(yellow("\nSaved. Re-run to continue where you left off."))
            return
        if res == SKIP:
            print(dim("  skipped"))
            i += 1
            continue
        if res == BACK:
            j = i - 1
            if j < 0:
                print(dim("  (already at the first item)"))
                continue
            forced.add(todo[j]["item_id"])
            store.responses.pop(todo[j]["item_id"], None)
            store.save()
            i = j
            continue
        store.put(item["item_id"], {**res, "secs": round(time.time() - t0, 1)})
        forced.discard(item["item_id"])
        i += 1

    n_done = sum(1 for it in items if it["item_id"] in store)
    print(green(f"\n{title}: {n_done}/{len(items)} answered."))


# ---------------------------------------------------------------------------
# statistics for the report
# ---------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for k/n (returns (lo, hi) in percent)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half) * 100, min(1.0, centre + half) * 100)


def prop(k: int, n: int) -> str:
    if n == 0:
        return "n/a"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:5.1f}%  [{lo:4.1f}, {hi:4.1f}]  ({k}/{n})"


def counts_table(counter: Counter, keys: Sequence[Tuple[str, str]], total: Optional[int] = None) -> List[str]:
    """One row per rubric key. The rubric labels carry a "name: gloss" for the
    annotator; the report keeps only the name so the columns line up."""
    n = total if total is not None else sum(counter.values())
    out = []
    for key, label in keys:
        short = label.split(":")[0].strip() or key
        out.append(f"    {short:<48} {prop(counter.get(key, 0), n)}")
    return out


def cohen_kappa(pairs: Sequence[Tuple[object, object]]) -> Optional[float]:
    """Cohen's kappa over (rater_a, rater_b) label pairs."""
    n = len(pairs)
    if n == 0:
        return None
    labels = sorted({str(a) for a, _ in pairs} | {str(b) for _, b in pairs})
    if len(labels) < 2:
        return 1.0
    agree = sum(1 for a, b in pairs if str(a) == str(b)) / n
    ca = Counter(str(a) for a, _ in pairs)
    cb = Counter(str(b) for _, b in pairs)
    chance = sum((ca.get(l, 0) / n) * (cb.get(l, 0) / n) for l in labels)
    if chance >= 1.0:
        return 1.0
    return (agree - chance) / (1 - chance)


# ---------------------------------------------------------------------------
# pack loading
# ---------------------------------------------------------------------------

def load_pack(pack_arg: Optional[Path]) -> Tuple[Dict, str]:
    """Load pack.json (explicit path, or the most recently written pack).

    Returns (pack, pack_name) where pack_name is the directory name used to key
    the annotation files."""
    if pack_arg:
        path = Path(pack_arg)
        if path.is_dir():
            path = path / "pack.json"
    else:
        cands = sorted(PACKS_DIR.glob("*/pack.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not cands:
            raise SystemExit(
                f"No pack found under {PACKS_DIR}. Build one first:\n"
                f"  python {HERE / 'prepare_samples.py'} --pilot        (needs the vLLM server)\n"
                f"  python {HERE / 'prepare_samples.py'} --offline      (stages 3+5 only, no LLM)")
        path = cands[0]
    if not path.exists():
        raise SystemExit(f"No pack at {path}.")
    pack = json.loads(path.read_text(encoding="utf-8"))
    return pack, path.parent.name


def stage_items(pack: Dict, stage: str) -> List[Dict]:
    return pack.get("stages", {}).get(stage, []) or []
