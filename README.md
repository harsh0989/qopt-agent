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

Connection settings come from `QOPT_PRIMARY_URI`, `QOPT_PRIMARY_DB`, `QOPT_SHADOW_URI`, `QOPT_SHADOW_DB` and `QOPT_MODEL`.

`seed` and `eval` drop and rebuild the `orders` and `customers` collections in the primary database. Do not point them at real data. The only guard is a refusal to run when primary and shadow are the same server and database name.

## Tests

    pytest tests/test_units.py           # no database needed
    pytest                               # also runs integration tests against localhost:27017

Integration tests use the databases `qopt_test_p` and `qopt_test_s` and drop them afterwards. They are skipped if no mongod is reachable. Set `QOPT_TEST_URI` to use another server.
