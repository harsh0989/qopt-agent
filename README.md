# qopt

An agent that reads MongoDB slow-query logs and `explain()` plans, proposes indexes or rewritten queries, and checks every proposal on a shadow database before recommending it.

## Layout

- `collector.py` reads `system.profile` on the primary and groups slow calls into query shapes.
- `analyzer.py` reduces an `explain("executionStats")` document to a few signals.
- `proposers.py` has three proposers: `heuristic` (ESR rules), `llm` (Anthropic API, forced tool call) and `adversarial` (known-bad proposals, used to measure the validator).
- `guard.py` rejects unsafe proposals before anything runs.
- `validator.py` applies each proposal on the shadow and applies the acceptance gates.
- `seed.py` builds the synthetic dataset and the planted slow workload.
- `evaluate.py` scores proposers on that workload.

See `DESIGN.md` for the decisions, the known weaknesses and the fixes.

## Data

There is no dataset to download. `qopt seed` generates it: `orders` (default 500,000 rows) and `customers` (at least 20,000 rows), deterministic from a fixed random seed.

## Setup

    docker compose up -d                 # primary on 27017, shadow on 27018
    pip install -e ".[llm,dev]"
    export ANTHROPIC_API_KEY=...         # only needed for --proposer llm

## Run

    qopt seed --orders 500000            # load the primary
    qopt clone                           # copy primary to shadow
    qopt workload --orders 500000        # turn on the profiler, run the planted slow queries
    qopt analyze --proposer heuristic
    qopt analyze --proposer llm

    # one command that does all of the above and prints the metrics table
    qopt eval --orders 200000 --proposers heuristic,adversarial,llm --out results.json

### Local models through Ollama

Ollama (0.14 or later) serves the Anthropic Messages API, so the LLM proposer can use a local model with no code change. The model must support tool calls (`gemma2` and `llama3` do not).

    export ANTHROPIC_BASE_URL=http://localhost:11434
    export ANTHROPIC_API_KEY=ollama      # any non-empty value
    qopt eval --proposers heuristic,adversarial,llm:qwen2.5:14b,llm:gemma4:latest

`llm:<model>` picks the model per proposer, so one eval can compare several. Ollama does not enforce the tool schema, so local models often send near-miss formats (keys as `[field, 1]` pairs, `"ASC"`, a missing `kind`). The parser repairs unambiguous slips, records each repair on the proposal, and the eval reports repaired proposals in their own column.

Connection settings come from `QOPT_PRIMARY_URI`, `QOPT_PRIMARY_DB`, `QOPT_SHADOW_URI`, `QOPT_SHADOW_DB` and `QOPT_MODEL`.

`seed` and `eval` drop and rebuild the `orders` and `customers` collections in the primary database. Do not point them at real data. The only guard is a refusal to run when primary and shadow are the same server and database name.

## Results

Three `qopt eval` runs at 500,000 orders on MongoDB 8.0 (one machine, primary and shadow as two databases on one server). Local models served by Ollama on an RTX 5090.

| proposer | slow shapes fixed | fix matches known-good index | median speedup | median latency |
|---|---|---|---|---|
| heuristic (ESR rules) | 15/15 | 15/15 | 281x | 153 ms -> 6.1 ms |
| gemma4 | 14/15 | 14/14 | 281x | 145 ms -> 5.7 ms |
| qwen2.5:14b | 11/15 | 11/11 | 333x | 121 ms -> 0.4 ms |
| adversarial (known-bad) | 0/15 | - | - | - |

The validator rejected all 30 adversarial proposals, including a rewrite that measured 218x faster but returned 1 row instead of 268, and accepted no fix that differed from the known-good one. The workload is synthetic and planted, so treat these as a harness check, not a benchmark (see `DESIGN.md`). Raw runs and the pooled summary are in `results/metrics/`; regenerate with `python results/metrics/summarize.py results/metrics/eval_*.json`.

## Tests

    pytest tests/test_units.py           # no database needed
    pytest                               # also runs integration tests against localhost:27017

Integration tests use the databases `qopt_test_p` and `qopt_test_s` and drop them afterwards. They are skipped if no mongod is reachable. Set `QOPT_TEST_URI` to use another server.
