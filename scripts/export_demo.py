"""Export real model output for the static demo page (docs/index.html).

usage: python scripts/export_demo.py [--users 8] [--plays 3] [--seed 2022]

Writes docs/demo-data.json. Everything in it comes from the trained artifacts in models/ and the
measurements in reports/; nothing is typed by hand. Users are a seeded random sample of people with
a watch history and several first-time plays in the test period, not a hand-picked set.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_validation import chronological_split, load_data
from src.feature_engineering import timestamps
from src.inference import RecommendationService
from src.ranking import build_candidates, feature_group, first_plays, score_model

ROOT = Path(__file__).resolve().parent.parent
TOP_K = 10
NEGATIVES = 99
HISTORY_SHOWN = 8
MIN_HISTORY = 30


def video_card(service, video_id):
    engineer = service.engineer
    code = int(engineer.video_ids.get_loc(video_id))
    return {
        "video_id": str(video_id),
        "category": engineer.categories[engineer.video_category[code]],
        "creator_id": int(engineer.videos.creator_id.iloc[code]),
        "duration_sec": round(float(engineer.video_duration[code]), 1),
    }


def explain(service, user_id, when, videos):
    """Per-group LightGBM contributions (log-odds style, sums to the raw score)."""
    requests = pd.DataFrame(
        {
            "user_id": user_id,
            "video_id": videos,
            "watch_time": 0.0,
            "timestamp": pd.to_datetime(np.full(len(videos), when.value), utc=True),
        }
    )
    columns = service.ranking_columns
    frame = service.engineer.transform(requests)[columns]
    contrib = service.ranker.predict(frame, pred_contrib=True)
    scores = score_model(service.ranker, frame)
    assert np.allclose(contrib.sum(axis=1), scores, atol=1e-6), "contributions must sum to score"
    groups = sorted({feature_group(c) for c in columns})
    result = []
    for row in contrib:
        by_group = {g: 0.0 for g in groups}
        for column, value in zip(columns, row[:-1]):
            by_group[feature_group(column)] += float(value)
        ordered = sorted(by_group.items(), key=lambda item: -abs(item[1]))[:3]
        result.append([{"group": g, "value": round(v, 3)} for g, v in ordered])
    return result


def replay(service, bundle, interacted, user_id, play, seed):
    """Rank of the video the user really played among it plus 99 sampled unplayed videos."""
    events = pd.DataFrame([play])[["user_id", "video_id", "timestamp"]]
    catalog = bundle.videos.video_id.to_numpy()
    uploads = timestamps(bundle.videos.upload_date)
    candidates = build_candidates(events, catalog, uploads, interacted, NEGATIVES, seed)
    features = service.engineer.transform(candidates.assign(watch_time=0.0))
    scores = score_model(service.ranker, features[service.ranking_columns])
    played = candidates.label.to_numpy() == 1
    position = int(1 + (scores > scores[played][0]).sum())
    order = np.argsort(-scores, kind="stable")[:5]
    return {
        "candidates": int(len(candidates)),
        "rank": position,
        "top5": [
            {
                **video_card(service, candidates.video_id.iloc[i]),
                "score": round(float(scores[i]), 3),
            }
            | {"was_played": bool(played[i])}
            for i in order
        ],
        "played_score": round(float(scores[played][0]), 3),
    }


def pick_users(bundle, test_plays, count, plays, seed):
    start = test_plays.timestamp.min()
    history = bundle.interactions[bundle.interactions.timestamp < start].groupby("user_id").size()
    later = test_plays.groupby("user_id").size()
    eligible = sorted(
        user
        for user in history.index
        if history[user] >= MIN_HISTORY and later.get(user, 0) >= plays
    )
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(eligible), size=min(count, len(eligible)), replace=False)
    return [eligible[i] for i in sorted(chosen)], len(eligible), rng


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=8)
    parser.add_argument("--plays", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2022)
    args = parser.parse_args()

    bundle = load_data(ROOT / "data")
    service = RecommendationService(ROOT / "models")
    test = chronological_split(bundle.interactions)["test"]
    keys = bundle.interactions.assign(_first=first_plays(bundle.interactions))
    first_keys = set(
        keys.loc[keys._first, ["user_id", "video_id", "timestamp"]].itertuples(index=False)
    )
    mask = [
        k in first_keys for k in test[["user_id", "video_id", "timestamp"]].itertuples(index=False)
    ]
    test_plays = test[np.asarray(mask)]
    interacted = bundle.interactions.groupby("user_id").video_id.agg(set).to_dict()
    users, eligible, rng = pick_users(bundle, test_plays, args.users, args.plays, args.seed)
    profiles = bundle.users.set_index("user_id")
    log = bundle.interactions.merge(
        bundle.videos[["video_id", "creator_id", "category", "duration_sec"]], on="video_id"
    )

    out_users = []
    for user_id in users:
        rows = test_plays[test_plays.user_id == user_id].sort_values("timestamp")
        picks = np.sort(rng.choice(len(rows), size=args.plays, replace=False))
        profile = profiles.loc[user_id]
        entry = {
            "user_id": user_id,
            "profile": {
                "activity": str(profile.user_active_degree),
                "registered_days": int(profile.register_days),
                "following": int(profile.follow_user_num),
                "fans": int(profile.fans_user_num),
            },
            "requests": [],
        }
        for n, pick in enumerate(picks):
            play = rows.iloc[pick]
            when = pd.Timestamp(play.timestamp)
            recent = log[(log.user_id == user_id) & (log.timestamp < when)].tail(HISTORY_SHOWN)
            result = service.recommend(user_id, TOP_K, when.isoformat())
            ids = [r["video_id"] for r in result["recommendations"]]
            reasons = explain(service, user_id, when, ids)
            favourites = set(result["user"]["top_categories"])
            recs = [
                {
                    "rank": i + 1,
                    **{k: r[k] for k in ("video_id", "category", "creator_id")},
                    "duration_sec": round(r["duration_sec"], 1),
                    "score": round(r["score"], 3),
                    "favourite_category": r["category"] in favourites,
                    "reasons": reasons[i],
                }
                for i, r in enumerate(result["recommendations"])
            ]
            entry["requests"].append(
                {
                    "time": when.strftime("%Y-%m-%d %H:%M"),
                    "history_events": result["user"]["history_events"],
                    "top_categories": result["user"]["top_categories"],
                    "candidates": result["candidates"],
                    "recent": [
                        {
                            "time": row.timestamp.strftime("%m-%d %H:%M"),
                            "video_id": row.video_id,
                            "category": row.category,
                            "creator_id": int(row.creator_id),
                            "duration_sec": round(float(row.duration_sec), 1),
                            "watch_sec": round(float(row.watch_time), 1),
                            "liked": bool(row.liked),
                        }
                        for row in recent.itertuples()
                    ],
                    "recommendations": recs,
                    "replay": {
                        "played": video_card(service, play.video_id),
                        **replay(service, bundle, interacted, user_id, play, args.seed + n),
                    },
                }
            )
        out_users.append(entry)

    ranking = json.loads((ROOT / "reports/ranking_results.json").read_text())
    training = json.loads((ROOT / "reports/training_results.json").read_text())
    latency = json.loads((ROOT / "reports/latency.json").read_text())
    models = ranking["models"]
    data = {
        "meta": {
            "model_version": service.version,
            "final_model": ranking["final_model"],
            "best_baseline": ranking["best_baseline"],
            "data": {
                k: training["data"][k]
                for k in ("users", "videos", "interactions", "categories", "first_interaction")
            }
            | {"last_interaction": training["data"]["last_interaction"]},
            "split": {k: training["split"][k]["rows"] for k in ("train", "validation", "test")},
            "test_queries": ranking["queries"]["test"],
            "protocol": ranking["protocol"],
            "sample": {"eligible_users": eligible, "seed": args.seed, "min_history": MIN_HISTORY},
        },
        "benchmark": [
            {
                "model": name,
                "family": entry["family"],
                "validation_ndcg10": round(entry["validation"]["ndcg@10"], 4),
                "test_ndcg10": round(entry["test"]["ndcg@10"], 4),
                "ci_low": round(entry["test_ci"]["ndcg@10"]["low"], 4),
                "ci_high": round(entry["test_ci"]["ndcg@10"]["high"], 4),
                "test_hr10": round(entry["test"]["hr@10"], 4),
            }
            for name, entry in sorted(models.items(), key=lambda kv: -kv[1]["test"]["ndcg@10"])
        ],
        "significance": ranking["significance_vs_best_baseline"],
        "ablations": [
            {
                "name": name,
                "test_ndcg10": round(row["test_ndcg@10"], 4),
                "difference": row["difference_vs_final"],
            }
            for name, row in ranking["ablations"].items()
        ],
        "feature_groups": ranking["feature_group_importance"],
        "latency": {
            "measured_at": latency["measured_at"][:10],
            "label": latency["label"],
            "rows": [
                {
                    k: row[k]
                    for k in (
                        "phase",
                        "concurrency",
                        "p50_ms",
                        "p95_ms",
                        "p99_ms",
                        "throughput_rps",
                    )
                }
                for row in latency["results"]
            ],
        },
        "users": out_users,
    }
    path = ROOT / "docs" / "demo-data.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, separators=(",", ":"), default=float))
    print(
        f"{len(out_users)} users, {path.stat().st_size / 1024:.0f} KB -> {path.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()
