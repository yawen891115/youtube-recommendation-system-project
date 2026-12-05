"""FastAPI service: like prediction, pre-watch recommendation and monitoring endpoints."""

import hashlib
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

from fastapi import APIRouter, FastAPI, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from .cache import CacheStore
from .inference import CANDIDATE_LIMIT, CONFIDENCE_BASIS, RecommendationService
from .metrics import CONTENT_TYPE, ApiMetrics
from .schemas import (
    BatchRequest,
    PredictionRequest,
    PredictionResponse,
    RecommendationRequest,
    request_time,
)

logger = logging.getLogger(__name__)
router = APIRouter()
MODEL_INFO_FIELDS = [
    "model_version",
    "model_name",
    "feature_columns",
    "training_cutoff",
    "embedding_cutoff",
    "feature_importance",
    "validation_metrics",
    "test_metrics",
    "ranking_model",
    "ranking_benchmark",
    "ranking_ablations",
    "ranking_feature_importance",
    "ranking_feature_group_importance",
]


@dataclass
class ApiState:
    """What the endpoints share. Stored on ``app.state.api``."""

    cache: CacheStore
    metrics: ApiMetrics
    rate_limit: int
    cache_ttl: int
    model_dir: str
    service: RecommendationService | None = None


def state_of(request: Request):
    return request.app.state.api


def loaded_service(state):
    if state.service is None:
        raise HTTPException(503, "Model unavailable. Run python -m src.train first.")
    return state.service


def cache_key(prefix, *parts):
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
    return f"{prefix}:{digest}"


async def enforce_rate_limit(request, state):
    client = request.client.host if request.client else "unknown"
    if not await state.cache.allow(client, state.rate_limit):
        raise HTTPException(
            429,
            "Request limit exceeded",
            headers={"Retry-After": str(60 - int(time.time()) % 60)},
        )


async def load_service(model_dir):
    try:
        limit = int(os.getenv("CANDIDATE_LIMIT", str(CANDIDATE_LIMIT)))
        return await run_in_threadpool(RecommendationService, model_dir, limit)
    except Exception:
        logger.exception("Model loading failed; prediction endpoints will return 503")
        return None


@asynccontextmanager
async def lifespan(app):
    state = app.state.api
    if state.service is None:
        state.service = await load_service(state.model_dir)
    await state.cache.ping()
    yield
    await state.cache.close()


async def observe_requests(request: Request, call_next):
    """Middleware: count every request and keep its latency."""
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "unmatched")
        elapsed = time.perf_counter() - start
        state_of(request).metrics.record_request(route, status, elapsed)
        logger.info("request route=%s status=%s latency_ms=%.3f", route, status, elapsed * 1000)


async def score_instances(state, instances):
    """Like probabilities for ``instances``, reading and filling the response cache."""
    service = loaded_service(state)
    start = time.perf_counter()
    records = [instance.to_record() for instance in instances]
    keys = [cache_key("prediction", service.version, record) for record in records]
    values = [await state.cache.get(key) for key in keys]
    hits = [value is not None for value in values]
    missing = [index for index, value in enumerate(values) if value is None]
    if missing:
        computed = await run_in_threadpool(
            state.metrics.time_model,
            "classifier",
            service.predict,
            [records[index] for index in missing],
        )
        for index, value in zip(missing, computed):
            values[index] = value
            await state.cache.set(keys[index], value, ttl=state.cache_ttl)
    for hit in hits:
        state.metrics.record_cache("predict", hit)
    state.metrics.predictions.inc(len(records))
    elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
    now = datetime.now(timezone.utc).isoformat()
    return [
        PredictionResponse(
            **value,
            model_version=service.version,
            response_time_ms=elapsed_ms,
            timestamp=now,
            cached=hit,
        )
        for value, hit in zip(values, hits)
    ]


async def rank_for_user(state, service, payload, when):
    """Run retrieval and ranking for one user; the result is what gets cached."""
    try:
        result = await run_in_threadpool(
            state.metrics.time_model,
            "ranker",
            service.recommend,
            payload.user_id,
            payload.top_k,
            when,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    user = result["user"]
    return {
        "user_id": payload.user_id,
        "model_version": service.version,
        "cold_start": user["history_events"] == 0,
        "history_events": user["history_events"],
        "top_categories": user["top_categories"],
        "recommendations": result["recommendations"],
        "candidate_count": result["candidates"],
        "candidate_limit": service.candidate_limit,
        "request_time": when.isoformat(),
    }


@router.get("/health")
async def health(request: Request, response: Response):
    state = state_of(request)
    ready = state.service is not None
    if not ready:
        response.status_code = 503
    return {
        "status": "ok" if ready else "not_ready",
        "model_loaded": ready,
        "cache_backend": state.cache.backend,
    }


@router.get("/model/info")
async def model_info(request: Request):
    service = loaded_service(state_of(request))
    metadata = service.metadata
    return {key: metadata.get(key) for key in MODEL_INFO_FIELDS} | {
        "ranking_feature_count": len(metadata["ranking_feature_columns"]),
        "candidate_limit": service.candidate_limit,
        "confidence_basis": CONFIDENCE_BASIS,
        "ranking_excludes_observed_watch_features": True,
    }


@router.post("/predict", response_model=PredictionResponse)
async def predict(payload: PredictionRequest, request: Request):
    state = state_of(request)
    await enforce_rate_limit(request, state)
    return (await score_instances(state, [payload]))[0]


@router.post("/predict/batch")
async def predict_batch(payload: BatchRequest, request: Request):
    state = state_of(request)
    await enforce_rate_limit(request, state)
    return {
        "predictions": await score_instances(state, payload.instances),
        "count": len(payload.instances),
    }


@router.post("/recommend")
async def recommend(payload: RecommendationRequest, request: Request):
    state = state_of(request)
    await enforce_rate_limit(request, state)
    service = loaded_service(state)
    start = time.perf_counter()
    when = request_time(payload.timestamp)
    key = cache_key("recommend", service.version, payload.user_id, payload.top_k, when.isoformat())
    body = await state.cache.get(key)
    hit = body is not None
    state.metrics.record_cache("recommend", hit)
    if not hit:
        body = await rank_for_user(state, service, payload, when)
        await state.cache.set(key, body, ttl=state.cache_ttl)
    state.metrics.recommendations.labels("cold_start" if body["cold_start"] else "known").inc()
    return body | {
        "cached": hit,
        "response_time_ms": round((time.perf_counter() - start) * 1000, 3),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/metrics")
async def prometheus_metrics(request: Request):
    return Response(state_of(request).metrics.render(), headers={"Content-Type": CONTENT_TYPE})


@router.get("/monitoring")
async def monitoring(request: Request):
    state = state_of(request)
    return state.metrics.summary() | {"cache_backend": state.cache.backend}


def create_app(service=None, cache=None, model_dir=None, rate_limit=None, cache_ttl=None):
    """Build the API. Arguments override the environment (used by tests)."""
    app = FastAPI(title="Video Recommendation API", version="2.0.0", lifespan=lifespan)
    app.state.api = ApiState(
        cache=cache or CacheStore(os.getenv("REDIS_URL")),
        metrics=ApiMetrics(),
        rate_limit=rate_limit
        if rate_limit is not None
        else int(os.getenv("REQUESTS_PER_MINUTE", "120")),
        cache_ttl=cache_ttl if cache_ttl is not None else int(os.getenv("CACHE_TTL_SECONDS", "60")),
        model_dir=model_dir or os.getenv("MODEL_DIR", "models"),
        service=service,
    )
    app.middleware("http")(observe_requests)
    app.include_router(router)
    return app


app = create_app()
