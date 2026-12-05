# Video Recommendation on KuaiRand

A short-video recommender trained on 100,000 real Kuaishou plays: a LightGBM
LambdaRank ranker over point-in-time watch-history features, compared with seven baselines on a
time-based split and served by FastAPI with a Redis cache.

**[Live demo](https://claude.ai/artifact/G4tu22LMTUNf5ZmCS78UCt)** (saved model output for sample users; page source in [docs/](docs/index.html))

| Test NDCG@10 (19,942 queries: 1 played video vs 99 unseen) | |
| --- | ---: |
| Best baseline, picked on validation (logistic regression) | 0.420 |
| **LightGBM LambdaRank** | **0.483** |
| Difference (paired bootstrap, 10,000 resamples) | +0.063 [+0.059, +0.066], p < 0.001 |

`/recommend` p95: 42 ms uncached (ranks 300 candidates), 2.2 ms on a Redis hit
(one client, 2 vCPUs, 2026-12-05).

```bash
pip install -r requirements-lock.txt
python -m src.train                                          # about 60 minutes on 2 CPU cores
docker compose -f deploy/docker-compose.yml up --build -d    # API :8000, UI :8501
```

Full tables, ablations and plots: [reports/ranking-report.md](reports/ranking-report.md).

| Path | Contents |
| --- | --- |
| `src/` | Features, training, ranking benchmark, API, Streamlit UI |
| `scripts/` | Data prep, latency benchmark, smoke test, demo export |
| `tests/` | Feature, leakage, metric, API and UI tests |
| `deploy/` | Dockerfile, Compose stack, Prometheus rules |
| `data/` `models/` `reports/` `docs/` | Dataset, trained artifacts, results, demo page |

Limits: evaluation samples 99 negatives per query and measures no online lift; the pointwise-objective
variant ties LambdaRank (+0.0009, p = 0.36); latency was measured
with the load generator on the API's own host.
