"""Figures and Markdown reports for the like classifier and the ranking benchmark."""

from .train_ranker import EXPERIMENT as RANKING_EXPERIMENT

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
ACCENT = "#2a78d6"
NEUTRAL = "#c3c2b7"


def pyplot():
    """matplotlib's pyplot with the non-interactive backend (reports run headless)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(NEUTRAL)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def generate_reports(result, directory):
    plot_classifier_overview(result, directory)
    write_experiment_report(result, directory)
    write_data_exploration(result, directory)


def plot_classifier_overview(result, directory):
    plt = pyplot()
    names = list(result["validation_models"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=SURFACE)
    values = [result["validation_models"][name]["auc"] for name in names]
    axes[0].barh(names, values, color=ACCENT, height=0.4)
    axes[0].axvline(0.5, color=MUTED, linewidth=1)
    axes[0].text(0.505, len(names) - 0.4, "chance", color=MUTED, fontsize=8)
    for index, value in enumerate(values):
        axes[0].text(value + 0.01, index, f"{value:.3f}", va="center", color=INK, fontsize=8)
    axes[0].set(xlim=(0, 1), xlabel="Validation ROC AUC")
    axes[0].set_title("Like classifier (post-watch), validation", loc="left", color=INK)
    counts = result["data"]["category_counts"]
    axes[1].barh(list(counts)[::-1], list(counts.values())[::-1], color=ACCENT, height=0.4)
    axes[1].set(xlabel="Catalog videos")
    axes[1].set_title("Ten largest video categories (primary tag)", loc="left", color=INK)
    for ax in axes:
        style_axes(ax)
    fig.tight_layout()
    fig.savefig(directory / "model-and-data-overview.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def write_experiment_report(result, directory):
    lines = [
        "# Experiment report: post-watch like classifier",
        "",
        "Results below come from 100,000 real KuaiRand-Pure plays with chronological holdouts. "
        "The pre-watch video ranker has its own report: [ranking-report.md](ranking-report.md).",
        "",
        "| Model | Validation AUC | Accuracy | Average precision |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, metrics in result["validation_models"].items():
        lines.append(
            f"| {name} | {metrics['auc']:.4f} | {metrics['accuracy']:.4f} | {metrics['average_precision']:.4f} |"
        )
    ranking = result["ranking_test"]
    lines += [
        "",
        f"Selected by validation AUC: **{result['selected_model']}**.",
        "",
        f"Held-out test AUC: **{result['test']['auc']:.4f}**; average precision: **{result['test']['average_precision']:.4f}** (like rate {result['split']['test']['positive_rate']:.2%}).",
        f"Pre-watch ranker ({ranking['model']}): test NDCG@10 **{ranking['ndcg@10']:.4f}** vs {ranking['best_baseline_ndcg@10']:.4f} for the best baseline ({ranking['best_baseline']}); paired bootstrap p = {ranking['paired_bootstrap_p_value']:.4g}.",
        "",
        "Probabilities are uncalibrated model scores. Interpret accuracy alongside AUC and average precision: likes are rare, so the majority-only accuracy baseline is high. Offline metrics do not establish online recommendation quality; no online CTR or watch-time uplift was measured.",
        "",
        "![Model comparison and catalog distribution](model-and-data-overview.png)",
        "",
        "## Protocol",
        "",
        "Plays are ordered by timestamp and split 64,000 / 16,000 / 20,000. Equal timestamps remain together. Label prevalence is reported for every split. Class weighting is applied within training rather than shuffling future records into the past.",
        "",
        "History aggregates use plays strictly before each prediction timestamp and are frozen at the training cutoff for validation and test. SVD uses only the first 10% of training history; warmup rows receive zero embeddings. Training and serving reuse the same serialized feature pipeline.",
        "",
        "Completion-rate features describe already-observed watch behavior for the like-prediction API. The pre-watch ranker excludes those features.",
        "",
        "Optuna and early stopping use validation only. The final model is selected before the held-out test is evaluated. The random seed is 42.",
        "",
        "## Reproduction",
        "",
        "Run `python -m src.train`. Exact dependency versions are recorded in `requirements-lock.txt`. See `training_results.json`, `optuna_trials.csv`, and `mlflow_runs.json` for the full measurements.",
        "",
    ]
    (directory / "experiment-report.md").write_text("\n".join(lines))


def write_data_exploration(result, directory):
    data = result["data"]
    signal = data["signal"]
    (directory / "data-exploration.md").write_text(
        "# Data exploration\n\n"
        f"The dataset holds {data['interactions']:,} real plays by {data['users']:,} users over a "
        f"catalog of {data['videos']:,} short videos ({data['videos_played']:,} of them played; "
        f"{data['categories']} primary-tag categories), from {data['first_interaction']} to "
        f"{data['last_interaction']}. Source: KuaiRand-Pure (Kuaishou), CC BY-SA 4.0; the "
        "subset rules are in `data/README.md`.\n\n"
        f"Like rate: {data['positive_rate']:.2%}. Share rate: {data['share_rate']:.2%}. "
        f"Long-view rate: {data['long_view_rate']:.2%}. Mean watch duration: "
        f"{data['mean_watch_seconds']:.1f} seconds. Plays longer than the video (rewatch "
        f"loops): {data['rewatch_rows']:,}. Plays dated before upload: "
        f"{data['interactions_before_upload']:,}.\n\n"
        "## Structure a pre-watch ranker can use (training split)\n\n"
        "| Check | Value |\n| --- | ---: |\n"
        f"| Share of plays on the top 1% of videos | {signal['top_1pct_videos_share_of_plays']:.1%} |\n"
        f"| Video popularity rank correlation, first vs second half of training | {signal['popularity_rank_correlation_first_vs_second_half']:.3f} |\n"
        f"| Plays of a creator the user had already played | {signal['plays_repeating_a_creator_already_played']:.1%} |\n"
        f"| Mean share of a user's plays in their top category (users with 5+ plays) | {signal['mean_top_category_share_users_with_5_plays']:.1%} |\n"
        f"| Test plays by users seen in training | {signal['test_users_seen_in_training']:.1%} |\n"
        f"| Test plays of videos seen in training | {signal['test_videos_seen_in_training']:.1%} |\n\n"
        "## Split distributions\n\n"
        + "\n".join(
            f"- {name}: {part['rows']:,} plays, {part['positive_rate']:.2%} liked, "
            f"{part['start']} to {part['end']}."
            for name, part in result["split"].items()
        )
        + "\n"
    )


def generate_ranking_report(ranking, signal, directory):
    plot_ranking_benchmark(ranking, directory)
    plot_feature_importance(ranking, directory)
    write_ranking_report(ranking, signal, directory)


def plot_ranking_benchmark(ranking, directory):
    plt = pyplot()
    models = ranking["models"]
    final, baseline = ranking["final_model"], ranking["best_baseline"]
    order = sorted(models, key=lambda name: models[name]["test"]["ndcg@10"])
    fig, ax = plt.subplots(figsize=(9, 4.4), facecolor=SURFACE)
    values = [models[name]["test"]["ndcg@10"] for name in order]
    low = [values[i] - models[name]["test_ci"]["ndcg@10"]["low"] for i, name in enumerate(order)]
    high = [models[name]["test_ci"]["ndcg@10"]["high"] - values[i] for i, name in enumerate(order)]
    colors = [ACCENT if name == final else NEUTRAL for name in order]
    labels = [f"{name} (best baseline)" if name == baseline else name for name in order]
    ax.barh(labels, values, color=colors, height=0.36)
    ax.errorbar(values, labels, xerr=[low, high], fmt="none", ecolor=INK_2, elinewidth=1, capsize=0)
    for index, value in enumerate(values):
        ax.text(
            value + high[index] + 0.004, index, f"{value:.3f}", va="center", color=INK, fontsize=8
        )
    ax.set_xlabel("Test NDCG@10 (1 played + 99 sampled videos per query; 95% bootstrap CI)")
    ax.set_title("Pre-watch ranking benchmark, chronological test split", loc="left", color=INK)
    ax.set_xlim(0, max(v + h for v, h in zip(values, high)) * 1.15)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(directory / "ranking-benchmark.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_feature_importance(ranking, directory):
    from matplotlib.ticker import PercentFormatter

    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=SURFACE)
    top = ranking["feature_importance"][:15][::-1]
    total = sum(row["gain"] for row in ranking["feature_importance"]) or 1.0
    shares = [row["gain"] / total for row in top]
    axes[0].barh([row["feature"] for row in top], shares, color=ACCENT, height=0.5)
    for index, value in enumerate(shares):
        axes[0].text(value + 0.003, index, f"{value:.1%}", va="center", color=INK, fontsize=8)
    axes[0].set_title("Top 15 features, share of total gain", loc="left", color=INK)
    groups = ranking["feature_group_importance"][::-1]
    axes[1].barh(
        [row["group"] for row in groups], [row["share"] for row in groups], color=ACCENT, height=0.3
    )
    for index, row in enumerate(groups):
        axes[1].text(
            row["share"] + 0.005, index, f"{row['share']:.1%}", va="center", color=INK, fontsize=8
        )
    axes[1].set_title("Gain share by feature family", loc="left", color=INK)
    for ax in axes:
        style_axes(ax)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    fig.tight_layout()
    fig.savefig(directory / "feature-importance.png", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def format_interval(row):
    """Mean paired difference with its 95% interval and p-value."""
    return (
        f"{row['mean_difference']:+.4f} [{row['low']:+.4f}, {row['high']:+.4f}], "
        f"p = {row['p_value']:.4g}"
    )


def protocol_section(ranking):
    protocol, queries = ranking["protocol"], ranking["queries"]
    return [
        "# Ranking report: pre-watch video ranker",
        "",
        "## Protocol",
        "",
        f"- Split: {protocol['split']}.",
        f"- Query: {protocol['query']}; {protocol['candidates_per_query']} candidates per query "
        f"(the played video + {protocol['candidates_per_query'] - 1} sampled videos).",
        f"- Negatives: {protocol['negatives']}. Training lists use "
        f"{protocol['train_negatives_per_query']} negatives per query.",
        f"- Features: {protocol['features']}; {ranking['ranking_features']} ranking features.",
        f"- Relevance: {protocol['relevance']}. Metric: {protocol['metric']}.",
        f"- Model selection: {protocol['model_selection']} (validation uses "
        f"{protocol['validation_queries_for_selection']:,} randomly chosen validation queries).",
        f"- Uncertainty: {protocol['confidence_intervals']}; {protocol['significance']}.",
        f"- Queries: train {queries['train']:,}, validation {queries['validation']:,}, "
        f"test {queries['test']:,} (all first-time plays in the test split).",
    ]


def results_section(ranking):
    models = ranking["models"]
    final, baseline = ranking["final_model"], ranking["best_baseline"]
    gain = ranking["significance_vs_best_baseline"]
    lines = [
        "",
        "## Results (test split, scored once)",
        "",
        "| Model | Family | Validation NDCG@10 | Test NDCG@10 [95% CI] | Test HR@10 | Test MRR | Test AUC |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in sorted(models, key=lambda n: -models[n]["test"]["ndcg@10"]):
        entry = models[name]
        ci = entry["test_ci"]["ndcg@10"]
        if name == final:
            label = f"**{name}**"
        else:
            label = f"{name} (best baseline)" if name == baseline else name
        lines.append(
            f"| {label} | {entry['family']} | {entry['validation']['ndcg@10']:.4f} | "
            f"{entry['test']['ndcg@10']:.4f} [{ci['low']:.4f}, {ci['high']:.4f}] | "
            f"{entry['test']['hr@10']:.4f} | {entry['test']['mrr']:.4f} | {entry['test']['auc']:.4f} |"
        )
    return lines + [
        "",
        f"Best baseline, chosen on validation NDCG@10 before testing: **{baseline}**.",
        "",
        f"**{final} minus {baseline}, test NDCG@10 (paired bootstrap over "
        f"{gain['queries']:,} queries, {gain['resamples']:,} resamples):** "
        f"{format_interval(gain)}.",
        "",
        "![Ranking benchmark](ranking-benchmark.png)",
    ]


def ablation_section(ranking):
    lines = [
        "",
        "## Ablations (same tuned parameters, one change each)",
        "",
        "| Variant | Features removed | Validation NDCG@10 | Test NDCG@10 | Final minus variant (paired) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, row in ranking["ablations"].items():
        lines.append(
            f"| {name} | {row['removed_features']} | {row['validation_ndcg@10']:.4f} | "
            f"{row['test_ndcg@10']:.4f} | {format_interval(row['difference_vs_final'])} |"
        )
    return lines


def frozen_history_section(ranking):
    frozen = ranking.get("frozen_history_sensitivity")
    if not frozen:
        return []
    models, final = ranking["models"], ranking["final_model"]
    rival = frozen["strongest_baseline_on_frozen_test"]
    by_score = sorted(frozen["test_ndcg@10"].items(), key=lambda item: -item[1])
    return [
        "",
        "## Sensitivity: histories frozen at the training cutoff",
        "",
        "Same trained models, but test features read training plays only, as a service "
        "without online feature updates would. Time-relative features (recency, 24-hour "
        "plays) then drift outside their training range over the 17-day test window.",
        "",
        "| Model | Test NDCG@10, full-log features | Test NDCG@10, frozen features |",
        "| --- | ---: | ---: |",
        *[
            f"| {name} | {models[name]['test']['ndcg@10']:.4f} | {value:.4f} |"
            for name, value in by_score
        ],
        "",
        f"With frozen features, {final} minus the strongest baseline under the same "
        f"features ({rival}): {format_interval(frozen['final_vs_strongest_frozen_baseline'])}.",
    ]


def importance_section(ranking, signal):
    optuna = ranking["optuna"]
    return [
        "",
        "## Feature importance (LightGBM gain)",
        "",
        "![Feature importance](feature-importance.png)",
        "",
        "| Feature family | Share of gain |",
        "| --- | ---: |",
        *[
            f"| {row['group']} | {row['share']:.1%} |"
            for row in ranking["feature_group_importance"]
        ],
        "",
        "Gain counts every split, including splits on noisy features, so a family can collect "
        "gain without improving NDCG; the ablation table is the causal check.",
        "",
        "## Reading the results",
        "",
        f"In training, the top 1% of videos receive {signal['top_1pct_videos_share_of_plays']:.1%} "
        f"of plays and {signal['plays_repeating_a_creator_already_played']:.1%} of plays repeat a "
        "creator the user had already played, so popularity, freshness and per-user watch history "
        "all carry signal. Sampled metrics (1 + 99 candidates) rank the true play among random "
        "catalog videos; they are not full-catalog metrics and do not establish online "
        "engagement lift.",
        "",
        f"Optuna: {optuna['trials']} trials, best validation NDCG@10 "
        f"{optuna['best_validation_ndcg@10']:.4f}. Full numbers: "
        "`ranking_results.json`, `ranker_optuna_trials.csv`, MLflow experiment "
        f"`{RANKING_EXPERIMENT}`.",
        "",
    ]


def write_ranking_report(ranking, signal, directory):
    lines = [
        *protocol_section(ranking),
        *results_section(ranking),
        *ablation_section(ranking),
        *frozen_history_section(ranking),
        *importance_section(ranking, signal),
    ]
    (directory / "ranking-report.md").write_text("\n".join(lines))
