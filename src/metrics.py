"""Prometheus metrics and the in-process request log behind /metrics and /monitoring."""

import time
from collections import deque
from datetime import datetime, timezone

import numpy as np
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

# Fine buckets between 5 and 100 ms keep histogram_quantile(0.95, ...) precise.
LATENCY_BUCKETS = (
    0.0025, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04,
    0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5,
)  # fmt: skip
UNTRACKED_ROUTES = {"/metrics", "/monitoring", "/health"}
CONTENT_TYPE = CONTENT_TYPE_LATEST


class ApiMetrics:
    """Counters and histograms of one API instance, plus its last ``window`` requests."""

    def __init__(self, window=1000):
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "recommendation_http_requests_total",
            "HTTP requests",
            ["route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "recommendation_http_duration_seconds",
            "End-to-end HTTP latency inside the API process",
            ["route"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.errors = Counter(
            "recommendation_http_errors_total",
            "HTTP responses with status >= 400",
            ["route", "status_class"],
            registry=self.registry,
        )
        self.cache_lookups = Counter(
            "recommendation_cache_requests_total",
            "Response cache lookups",
            ["endpoint", "result"],
            registry=self.registry,
        )
        self.model_seconds = Histogram(
            "recommendation_model_seconds",
            "Feature building plus model scoring time",
            ["model"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.predictions = Counter(
            "recommendation_predictions_total", "Instances scored", registry=self.registry
        )
        self.recommendations = Counter(
            "recommendation_requests_total",
            "Recommendation lists served",
            ["user_type"],
            registry=self.registry,
        )
        self.events = deque(maxlen=window)
        self.cache_counts = {"hit": 0, "miss": 0}

    def record_request(self, route, status, seconds):
        self.requests.labels(route, str(status)).inc()
        self.latency.labels(route).observe(seconds)
        if status >= 400:
            self.errors.labels(route, f"{status // 100}xx").inc()
        if route not in UNTRACKED_ROUTES:
            self.events.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "route": route,
                    "status": status,
                    "latency_ms": round(seconds * 1000, 3),
                }
            )

    def record_cache(self, endpoint, hit):
        result = "hit" if hit else "miss"
        self.cache_lookups.labels(endpoint, result).inc()
        self.cache_counts[result] += 1

    def time_model(self, model, function, *args):
        """Call ``function(*args)`` and record how long the model step took."""
        start = time.perf_counter()
        try:
            return function(*args)
        finally:
            self.model_seconds.labels(model).observe(time.perf_counter() - start)

    def render(self):
        """Prometheus text exposition."""
        return generate_latest(self.registry)

    def summary(self):
        """Recent-request statistics for the /monitoring endpoint."""
        rows = list(self.events)
        lookups = self.cache_counts["hit"] + self.cache_counts["miss"]
        summary = {
            "window_requests": len(rows),
            "error_rate": sum(row["status"] >= 400 for row in rows) / max(len(rows), 1),
            "mean_latency_ms": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "cache_hit_ratio": self.cache_counts["hit"] / lookups if lookups else 0.0,
            "cache_lookups": lookups,
        }
        if rows:
            latencies = np.array([row["latency_ms"] for row in rows])
            summary["mean_latency_ms"] = float(latencies.mean())
            summary["p50_latency_ms"] = float(np.percentile(latencies, 50))
            summary["p95_latency_ms"] = float(np.percentile(latencies, 95))
        return summary | {"events": rows}
