# Design decisions, weaknesses and fixes

## What was and was not verified

Verified (on a MongoDB 8.3.7 build from conda-forge, Python 3.12):
- 30 tests pass: 19 unit tests with no database, 11 integration tests against a real mongod.
- Mutation checks: breaking the result-equality gate, the getMore attribution, and the index cleanup each made a test fail.
- A 200k-order eval run before the last collector fix: the heuristic proposer fixed all 4 slow shapes it saw (median speedup about 118x) and the adversarial proposer had 100% of its proposals rejected.

Verified later (MongoDB 8.0.38, Python 3.14, Windows; results in `results/metrics/`):
- All tests pass on 8.0, the version `docker-compose.yml` uses.
- Three 500k-order eval runs after the collector fix: all 5 planted slow shapes are found, including `rare_status_recent`, and the `fast_by_id` control never shows up as slow.
- `LLMProposer` ran against real model output: qwen2.5:14b and gemma4 served by Ollama through its Anthropic-compatible API. Neither follows the tool schema exactly (see decision 7).

Not verified:
- `LLMProposer` has never called the Anthropic API itself, only Ollama's implementation of it.
- Primary and shadow ran as two databases on one mongod, not two servers. Timings come from one machine. Regenerate them on yours before quoting them.

## Decisions

1. Validate on a shadow database instead of trusting the model. LLM index advice is plausible and often wrong. Applying it to a copy turns an opinion into a measurement. Cost: you need a full copy of the data.
2. Indexes first, rewrites second. An index cannot change query results, so the validator only has to check speed. A rewrite can change results, so it must also pass result equality. Both are supported, but the baselines and the eval focus on indexes.
3. Acceptance gates, all required: results identical, every new index appears in the winning plan, median speedup of at least 2x and at least 20 ms saved, no more documents examined than the original, new index no larger than 50% of the collection data. The "index is used" gate catches proposals that look faster only because of timing noise. The absolute saving gate stops "10x faster" claims on queries that took 2 ms.
4. Result equality by streaming fingerprint. Each document is hashed and the hashes are summed mod 2^64, so row order does not matter and memory use is constant. Floats are rounded to 9 significant digits because `$sum` over a different scan order differs in the last bits. For sort plus limit queries, rows tied on the sort key can legitimately differ, so only the ordered sort-key values are compared.
5. Shapes, not individual queries. The collector replaces literal values with placeholders and groups calls by shape, then ranks by total time consumed, not by worst single call. A 200 ms query run 10,000 times matters more than a 5 s query run once.
6. The analyzer searches the explain tree by key instead of fixed paths. Find, classic aggregate (`$cursor` stage) and slot-based aggregate (`queryPlan` nesting) all lay explain out differently.
7. LLM output goes through a forced tool call with a JSON schema, then pydantic validation. Unambiguous format slips (keys as `[field, dir]` pairs or one level too deep, `"ASC"`/`"DESC"`, a null `kind`, an object where a list belongs) are repaired, and each repair is recorded on the proposal so the eval reports clean and repaired output separately. Anything still malformed is dropped and counted, since a model that often returns malformed output is itself a finding. Repairing is safe because a repaired proposal still has to pass every validator gate. Without it, local models served by Ollama, which does not enforce the schema, scored 0-33% even though their advice was mostly right.
8. A guard layer runs before anything executes. It blocks `$out`, `$merge`, `$function`, `$accumulator` and `$where`, limits proposals to 3 indexes of up to 4 fields, and rejects `_id` and `$`-prefixed field names. The model reads data that can contain adversarial text, so its output is treated as untrusted.
9. Experimental indexes are always dropped in a `finally` block, and the run raises if a drop fails. A polluted shadow would invalidate every later measurement.
10. Three proposers in the eval. The heuristic ESR proposer is the baseline the LLM must beat, otherwise "the LLM works" means nothing. The adversarial proposer emits known-bad proposals (an unrelated index, a rewrite that drops a condition), which gives the "bad suggestions caught" metric a ground truth.
11. The seeded `customers` collection is at least 20,000 documents. With a small foreign collection the planner picks a hash join for `$lookup` and the planted slow case disappears.

## Bugs found while building (good interview material)

- The profiler logs a `find` with only the time of its first batch. Later batches are separate `getmore` entries. Queries with large result sets looked fast and were never analysed. Fix: add getMore time to the originating call by cursor id, and rebuild the call from `originatingCommand` when the find itself was too fast to be logged.
- Explain reports the foreign collection of a `$lookup` as `db.collection`. The first version tried to create an index on a collection literally named `db.collection`. Fix: strip the database prefix in the analyzer.

## Weaknesses and possible fixes

1. Single-query view. Each proposal is judged on one query. An index that speeds one query adds write cost and may duplicate or overlap indexes proposed for others. Fix: evaluate proposals against the whole slow workload, measure write throughput on the shadow, and consolidate overlapping indexes.
2. Thresholds are arbitrary. The 2x, 20 ms and 50% values are defaults, not derived. Fix: make them per-collection or per-SLO and calibrate against production latency targets.
3. Timing noise. Five runs and a median on a shared machine is not rigorous. Fix: more runs with a confidence interval, cache control, and compare plan metrics (`totalDocsExamined`, `totalKeysExamined`), which are deterministic, as the primary signal.
4. Result equality is weaker than it looks. Sort plus limit compares only sort keys, so a rewrite that returns different tied rows passes. Results above 200,000 documents cannot be verified and are rejected. Fix: add a deterministic tie-breaker on `_id` for verification, and verify large results by sampling or by aggregate fingerprints computed server side.
5. The shadow is a static copy. It has the same data but not the same load, cache state or data growth, and a query that is fast on today's data can be slow on next year's. Fix: restore from a recent backup, replay the workload concurrently, and test at 2x data size.
6. Parameter sensitivity. The collector keeps the slowest example of a shape as the representative. A shape that is slow only for some values may get an index tuned to that one value. Fix: validate against several sampled parameter sets per shape.
7. The profiler is a weak source. `system.profile` is a capped collection (1 MB by default), so a busy system evicts entries quickly, and truncated commands are skipped. Fix: read from Atlas or the slow query log, or use a larger profile cap, and sample at level 2 for short windows.
8. Rule coverage. The heuristic proposer does not handle `$or`, `$text`, `$expr`, partial or sparse indexes, or covered queries. The LLM can propose those, but the validator only checks that the plan uses the index and that results match. Fix: add rules, and add partial index support to the guard and the validator.
9. Data sent to the API. The prompt includes one sample document per collection. That can contain personal data. Fix: redact or synthesize the sample, or run a local model.
10. Cloning reads the whole primary through a client. It is fine for a demo and wrong for real data. Fix: restore from backup, or use `mongodump`/`mongorestore`, or a secondary.
11. The metrics come from a planted workload that the heuristic baseline was partly shaped around. Treat the numbers as a harness check, not a benchmark. Fix: replay a real or public workload and report results per failure type.
