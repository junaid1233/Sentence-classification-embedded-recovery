# Error analysis (Task 3.2)

Two models were run on all three packs with the same prompts (`prompts/`): **Groq `openai/gpt-oss-120b`** (the model set in `config.py`) and **Gemini `gemini-3.5-flash-lite`**. Predictions for both are in `section3/runs/`.

## Results

| Pack | Groq gpt-oss-120b | Gemini 3.5 Flash-Lite | Embedded used, Groq (correct / used) |
|---|---|---|---|
| A (15) | 8 = **53.3%** | 8 = **53.3%** | 1 / 3 |
| B (59) | 35 = **59.3%** | 41 = **69.5%** | 4 / 9 |
| C (51) | 35 = **68.6%** | 37 = **72.5%** | 6 / 13 |

**No pack reaches 80% with either model, so the acceptance criterion is not met.** The prompts were written before any run; these are their honest first results. Gemini is better on B and C and 4 to 5 times faster per pack (about 1.5 minutes versus 7 to 8 with Groq's request gap); Groq at temperature 0 repeated the same errors when pack A was re-run, while Gemini ignores `temperature` and flipped 2 to 3 unrelated utterances between runs.

## Worst pack: A. Top (gold → predicted) confusions

Pack A is worst for both models. Gemini's three most frequent confusions (2 each):

| Confusion | Hypothesised cause |
|---|---|
| Compound-complex → Compound | The model sees the coordination (`, and ...`) but misses a dependent clause: a relative clause (*people who teach...*), an omitted-*that* complement (*I think they're reconcilable*), or *rather than*. My subordinator list names conjunctions, not relative or complement clauses. |
| Compound-complex → Complex | Very long utterances: the subordination is seen, but a second independent clause after a comma or *but* is missed. |
| Complex → Incomplete | Long sentences with a weak or buried main verb go to `Incomplete`; the Embedded agent then finds nothing (1 of 4 correct). The gold treats them as complete. |

Groq's top confusion on A is Compound-complex → Complex (2), the same under-counting of clauses; its other five errors occur once each. On Groq the largest error group is elsewhere: pack B, where gold `Incomplete` is predicted `Complex` (7) or `Simple` (5), i.e. 12 of its 24 errors sit on the `Incomplete` boundary. Gemini's pack B errors are mostly gold `Simple` called `Compound` or `Complex` (11 of 18) in disfluent child narration.

## One prompt change I tried

**Change (Classifier `Incomplete` rules):** (1) a finished question with its own subject and verb is classified by its clauses, not `Incomplete`; (2) length, fillers or asides alone never make an utterance `Incomplete`. It was motivated by the pack A errors above.

| Run | Before | After |
|---|---|---|
| Gemini, pack A | 8 / 15 | 6 / 15 |
| Gemini, pack B | 41 / 59 | 38 / 59 |
| Gemini, pack C | 37 / 51 | 37 / 51 |
| Groq, pack A | 8 / 15 | 8 / 15 (same seven errors) |

**It did not help.** On Gemini, `Incomplete`-related errors rose in packs B (6 to 8) and C (1 to 4). On Groq I tested pack A only, because a second full run would approach Groq's daily request limit; there it changed nothing. I **reverted the change**: the committed prompt and predictions are the "before" version. With 15 to 59 items per pack, a 2 to 3 item difference is within noise on Gemini, so the fair conclusion is "no benefit shown".

## Column to add for Embedded-agent utterances

Add **"via Embedded"** to each gold row of the confusion matrix: how many utterances went through the Embedded agent and how many of those ended correct. A second split, **recovered** (`found: true`) versus **not recovered** (stayed `Incomplete`), shows whether the Embedded agent helps or only adds noise. `eval.py` already prints the first count (`Embedded (ok/used)`) when predictions carry `embedded_used`; the per-gold-row split is the missing step.

## Next steps (not done)

- Add relative and complement clauses to the Classifier's subordination rules, then re-run each pack and compare against these tables.
- Review the `Incomplete` rules separately for Groq, which sends many gold `Incomplete` utterances to `Complex` or `Simple`.
