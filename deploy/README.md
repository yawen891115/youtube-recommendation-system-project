# Deployment and operations

Run everything from the repository root. The stack needs Docker with Compose v2 and uses CPU
inference only.

```bash
docker compose -f deploy/docker-compose.yml up --build -d --wait --wait-timeout 240
python scripts/smoke_test.py --stack
docker compose -f deploy/docker-compose.yml down        # add -v to also delete volumes
```

The API loads `models/` through a read-only mount. Redis starts first; the UI, MLflow and
Prometheus wait for the API to be healthy. Published ports bind to `127.0.0.1` only. There is no
authentication, so put a proxy with auth in front before exposing it.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_DIR` | `models` | Directory of trusted model artifacts |
| `REDIS_URL` | unset (Compose: `redis://redis:6379/0`) | Cache and rate-limit store; without it the API uses bounded in-process state |
| `REQUESTS_PER_MINUTE` | `120` | Per-client-IP limit for prediction and recommendation requests |
| `CACHE_TTL_SECONDS` | `60` | Lifetime of cached responses (keys include the model version) |
| `CANDIDATE_LIMIT` | `300` | Videos retrieved per recommendation before ranking |
| `REPLAY_TIME` | `2022-05-08T16:00:00Z` in Compose | Request time when a request has no `timestamp`; the data ends in May 2022 |
| `API_BASE_URL` | `http://127.0.0.1:8000` | API address used by the Streamlit UI |

`/health` returns 503 when the model files are missing, corrupt or from another version; the
prediction endpoints then return 503 as well, never a placeholder model. If Redis is down, the
API falls back to in-process state (a single-process rate limit only).

## Monitoring

Prometheus scrapes `/metrics` every 5 s and evaluates `monitoring/rules.yml`: p95 latency per
route, error ratios and cache hit ratio, with alerts for `/recommend` p95 above 100 ms and a 5xx
ratio above 1%. `/monitoring` keeps the last 1,000 requests in memory for the Streamlit page.

## Training and experiments

```bash
python -m src.train        # about 26 minutes on 2 CPU cores
MLFLOW_DISABLE_TELEMETRY=true mlflow server --backend-store-uri sqlite:///experiments/mlflow.db
```

MLflow holds two experiments: `ranking-benchmark` (one run per ranking model, the Optuna trace
and the paired bootstrap result) and `like-classifier`. Readable exports are in
`reports/mlflow_runs.json` and the two `*optuna_trials.csv` files. Restart the API after replacing
`models/`.

## Latency benchmark

```bash
REQUESTS_PER_MINUTE=1000000 CACHE_TTL_SECONDS=600 uvicorn src.api:app --port 8000
python scripts/benchmark_latency.py --requests 1000 --concurrency 1 4 8
```

## CI

`.github/workflows/ci.yml` runs lint, tests, data validation and a model-load check, then builds
and starts the whole Compose stack and runs `scripts/smoke_test.py --stack`.
