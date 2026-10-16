# Prompts

One prompt set, `*_multi.txt`, serves every target language; `registry.load_prompt_set(lang)`
loads it together with the language's "not stated" sentinel (`registry.NOT_STATED`).
Using the same prompts for every language keeps question banks comparable: no language
benefits from prompt tuning, and adding a language only means registering its sentinel.

The prompt files are hashed into the LLM cache key (`teacher_primitives.LLMCache`), so
editing one invalidates every cached response that used it and yields a different bank
from the released ones in `data/qa_banks/`.

## The content-unit scheme

| file | stage |
|---|---|
| `extract_units_multi.txt` | the sentence -> a flat list of verbatim content spans, found via a category checklist that is **not** reported |
| `extract_verbs_multi.txt` | a verb-only pass, unioned with the spans (the span prompt systematically drops the finite verb) |
| `extract_participants_multi.txt` | a pronoun-only pass for who acts and who is acted on, unioned with the spans (the span prompt excludes pronouns) |
| `gen_qa_from_unit_multi.txt` | one span, marked in place with `⟦ ⟧` -> the questions the sentence answers about that occurrence, each with its answer. Probes the span at several granularities, so a compound yields its head and its modifier separately |
| `dedup_unit_multi.txt` | one span's own candidate questions -> the subset that probes distinct content, rewordings dropped (at least one candidate always survives) |
| `gen_distractors_multi.txt` | question + answer -> exactly four wrong options, each of which must actually answer the question so the item cannot be solved by elimination |
| `answerer_multi.txt` | answer a 6-option MCQ given a passage (shared by the gates and by scoring) |

`dedup_unit` is scoped to ONE span per call. A per-reference version, handed every
candidate at once and asked for a per-item verdict, empties about 17.6% of spans
outright. It also does not judge across spans: probing one fact at several granularities
is wanted, and so are two items sharing an answer, which is how a translation preserving
half a conjunction earns partial credit.

Why this shape: asking one call to choose a question, decide its answer *and* invent
four constrained distractors fails two ways on telegraphic source text. Extraction
collapses to bare noun phrases whose binding the generator then invents, and on short
formulaic sentences the accumulated constraints make the LLM emit nothing at all rather
than risk breaking a rule. Splitting separates finding content from saying something
about it, and pays for distractors only on items that survive screening. See
`src/qa_evaluation/pipeline/unit_pipeline.py`.

## Auxiliary (`auxiliary/`, language-agnostic)

| file | stage |
|---|---|
| `ambiguity_prompt.txt` | the single-answer gate: lists every option the passage supports; an item with more than one is rejected |
