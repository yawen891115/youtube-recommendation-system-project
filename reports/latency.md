# Latency benchmark

Measured 2026-12-05T17:59:50.956701+00:00 against `http://127.0.0.1:8000` (sandbox-2cpu); cache backend `redis`. Closed-loop clients; 1000 requests per phase; 10% of /recommend requests are new (cold-start) users. Client-side latency includes HTTP and JSON; server p95 comes from the API's Prometheus histogram over the same interval (bucket-interpolated).

| Phase | Concurrency | p50 ms | p95 ms | p99 ms | Throughput req/s | Cache hits | Errors | Server p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| recommend_cache_miss | 1 | 31.9 | 42.3 | 51.5 | 31 | 0% | 0.0% | 40.7 |
| recommend_cache_hit | 1 | 1.4 | 2.2 | 3.2 | 633 | 100% | 0.0% | 2.4 |
| predict_cache_miss | 1 | 5.5 | 7.4 | 8.5 | 173 | 0% | 0.0% | 9.3 |
| recommend_cache_miss | 4 | 75.5 | 111.2 | 129.1 | 52 | 0% | 0.0% | 120.9 |
| recommend_cache_hit | 4 | 4.6 | 6.3 | 7.8 | 752 | 100% | 0.0% | 5.0 |
| predict_cache_miss | 4 | 21.2 | 30.7 | 35.5 | 177 | 0% | 0.0% | 27.1 |
| recommend_cache_miss | 8 | 155.1 | 252.9 | 287.6 | 50 | 0% | 0.0% | 248.6 |
| recommend_cache_hit | 8 | 8.3 | 9.0 | 11.2 | 733 | 100% | 0.0% | 9.8 |
| predict_cache_miss | 8 | 43.9 | 57.4 | 64.3 | 171 | 0% | 0.0% | 49.6 |
