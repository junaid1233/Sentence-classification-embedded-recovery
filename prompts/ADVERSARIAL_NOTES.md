# Adversarial Notes - Misclassification Traps

All sentences below are **synthetic** (written for this document). None is copied from `fixtures/` or from any evaluation pack.

Labels: `Simple`, `Compound`, `Complex`, `Compound-complex`, `Incomplete`. Clause counts use the definitions in `classifier_system.md`.

## Part 1 - One likely misclassification per label

| # | Gold label | Synthetic sentence | Likely wrong label | Why a model gets it wrong | How the prompt guards against it |
|---|---|---|---|---|---|
| 1 | `Simple` | "After the long rainy afternoon, the kids on our street and their dogs played in the muddy park." | `Complex` | The model sees *After* and assumes a subordinate clause. But *After the long rainy afternoon* is a prepositional phrase: it has no subject-verb pair of its own. There is one clause. | "Common traps" and the clause-counting steps tell the model to count subject + finite verb units, not subordinating words. |
| 2 | `Compound` | "It was getting late, so we left." | `Complex` | *so* looks like *so that* (a subordinator). Here it is a coordinating conjunction joining two independent clauses. Neither clause depends on the other. | Coordinators list includes *so*, *yet*, *then*; the subordinator list only has *so that*. |
| 3 | `Complex` | "What he told us surprised everyone." | `Simple` | Only one verb pair is visible at the surface (*surprised*). The model misses that *What he told us* is a noun clause acting as the subject, so it is a subordinate clause. | Subordinate-clause list includes embedded questions and content clauses (*what*, *that*, *why*, *how*). |
| 4 | `Compound-complex` | "I stayed home, and my sister, who had a cold, slept all day." | `Compound` | The relative clause *who had a cold* sits in the middle of the second clause and is easy to skip. Two main clauses are obvious, so the model stops counting. | The decision procedure says to find subordinate clauses separately, including relative clauses (*who, which, that*). |
| 5 | `Incomplete` | "When my brother came home and then." | `Complex` | The model sees a subordinate clause (*When my brother came home*) and a conjunction and calls it Complex. But there is **no independent clause**: nothing is being said *when* he came home. | Rule: "Subordinate clause with no main clause = `Incomplete`". |

## Part 2 - Two Incomplete cases and the Embedded agent

The Classifier labels both `Incomplete`. Routing in code then sends **only these** to the Embedded agent.

### Case A - Embedded **should** recover

- **Utterance:** "Okay so the, um, the thing, when it got dark we went inside and then"
- **Classifier output (expected):** `Incomplete` (the utterance trails off after *and then*, and the opening is a false start).
- **Embedded output (expected):**
  `{"id": "...", "embedded_sentence": "when it got dark we went inside", "classification": "Complex", "found": true}`
- **Why:** the stretch *when it got dark we went inside* is contiguous, copied exactly, and has a main clause (*we went inside*) plus a subordinate clause (*when it got dark*). The leftover pieces (*the thing*, *and then*) are ignored, not repaired.
- **Expected final label:** `Complex` (the `Incomplete` label is discarded).
- **Trap:** a model may extract a cleaned-up version (*We went inside when it got dark*) or only *we went inside*. Both are wrong: the text must be verbatim, and the highest-complexity clause must win.

### Case B - Embedded should **not** recover

- **Utterance:** "Because the dog, and then my, the red one, when"
- **Classifier output (expected):** `Incomplete`.
- **Embedded output (expected):**
  `{"id": "...", "embedded_sentence": null, "classification": "Incomplete", "found": false}`
- **Why:** every piece fails the definition. *Because the dog* and *when* are subordinate openings with no main clause, *my* and *the red one* are noun phrases, and nothing has a finite verb that can stand alone. Making a sentence out of this would require adding words.
- **Expected final label:** `Incomplete`.
- **Trap:** a model may "helpfully" build *The dog is the red one* or label a piece `Simple`. That violates the no-corrections and no-invention rules.

## Routing notes for tests

- Part 1 sentences 1-4 should **never** reach the Embedded agent (the Classifier should not return `Incomplete` for them). If one does, the test must still show the Embedded agent is called only for rows labeled `Incomplete`.
- Part 1 sentence 5, Case A, and Case B all reach the Embedded agent. Case A ends as `Complex`; sentence 5 and Case B should stay `Incomplete`.
- If the Embedded agent returns a malformed or invalid result, the merge keeps `Incomplete`.
