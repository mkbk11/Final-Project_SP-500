"""Interactive diagnostics backed by saved experiments and original labels."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import data_loader as dl
from utils.metrics import classification_metrics
from utils.visualization import NAVY, PALETTE, RED, SPLIT_COLORS, STATE_COLORS, bar, chart, data_table, download, fmt, header, heatmap, insight, kpis, section, style


def leakage():
    section("Follow the information clock", "Features are known at signal-day close. Entry and settlement are later trading sessions.")
    a, b = st.columns([2, 1])
    mode = a.radio("Assignment rule", ["Chronological", "Random assignment"], horizontal=True)
    seed = b.selectbox("Saved random split seed", list(range(42, 52)), disabled=mode == "Chronological")
    assigned, boundaries = dl.split_assignments(seed=seed if mode != "Chronological" else None)
    fig = px.scatter(assigned, x="signal_date", y="split", color="split", color_discrete_map=SPLIT_COLORS,
                     category_orders={"split": ["Train", "Validation", "Test", "Removed boundary"]},
                     hover_data=["trade_date", "settle_date", "target_return"], render_mode="webgl")
    fig.update_traces(marker=dict(size=4, opacity=0.65))
    style(fig, 285, "Sample membership").update_layout(hovermode="closest", showlegend=False)
    chart(fig, "split_membership")
    st.caption("Assignments are reconstructed deterministically from Notebook 07's existing rules. No model is fitted. Each collection remains internally date-sorted after random assignment.")
    kept = assigned.loc[assigned.split != "Removed boundary"]
    test_dates = kept.loc[kept.split == "Test", "signal_date"].tolist()
    chosen = st.select_slider("Inspect a test prediction date", options=test_dates, value=test_dates[0], format_func=lambda d: d.strftime("%Y-%m-%d"))
    row = kept.loc[kept.signal_date == chosen].iloc[0]
    training = kept.loc[kept.split == "Train"]
    future_n = int((training.settle_date > chosen).sum())
    kpis([
        ("Signal date", f"{chosen:%Y-%m-%d}", "After market close"),
        ("Entry → settlement", f"{row.trade_date:%m-%d} → {row.settle_date:%m-%d}", f"{row.trade_date.year} · next opens"),
        ("Unavailable training labels", f"{future_n:,}", f"Of {len(training):,} training examples", "negative" if future_n else "positive"),
    ])
    if mode == "Chronological":
        insight("A deployable temporal order", "For the selected test date, all training labels have already settled. Scaling, early stopping, and model choices must also respect their training/validation boundaries.")
    else:
        insight("Membership changes; dates stay ordered", "Random assignment places later observations in training for earlier test dates. This violates this project's forward-prediction setting and changes the market composition of each set. It is distinct from explicitly inserting a future-valued feature.")
    with st.expander("Inspect boundary-crossing labels", expanded=False):
        border = st.selectbox("Partition boundary", ["Validation", "Test"])
        t = boundaries[border]
        chrono, _ = dl.split_assignments()
        nearby = chrono.loc[(chrono.trade_date >= t - pd.Timedelta(days=7)) & (chrono.trade_date <= t + pd.Timedelta(days=7)), ["signal_date", "trade_date", "settle_date", "split"]]
        st.markdown(f"The next partition's **first entry date is {t:%Y-%m-%d}**. Previous-partition labels must settle strictly before that date. A label settling on the boundary is removed.")
        data_table(nearby)
    section("Two different experiments")
    experiment = st.radio("Saved evidence", ["Intentional future-feature leakage", "Random vs. chronological split"], horizontal=True)
    task = st.selectbox("Prediction task", ["Classification", "Regression"], key="leak_task")
    metric = "roc_auc" if task == "Classification" else "rmse_bp"
    all_results = dl.table("all_test_metrics")
    q = all_results.loc[all_results.task == task.lower()].copy()
    if experiment.startswith("Intentional"):
        q = q.loc[q.method == "Chronological"].copy()
        q["Experiment"] = q.feature_mode.map({"clean": "Historical features", "leak": "+ Future intraday return"})
        chart(bar(q, "Experiment", metric), "intentional_leak")
        st.caption("Same 752 test samples and XGBoost settings; the leaked feature is t+1 intraday return, unavailable at the t signal. Classification depth=3, min_child_weight=5. Regression rounds are selected by validation RMSE.")
    else:
        random = q.loc[q.method == "Random"]
        time = q.loc[(q.method == "Chronological") & (q.feature_mode == "clean")].iloc[0]
        fig = go.Figure(go.Scatter(x=random.seed.astype(int), y=random[metric], mode="lines+markers", name="Random split", line=dict(color=PALETTE[1])))
        fig.add_hline(y=time[metric], line_dash="dash", line_color=NAVY, annotation_text="Chronological baseline")
        style(fig, 350, "ROC-AUC ↑" if metric == "roc_auc" else "RMSE (bps) ↓")
        fig.update_xaxes(title="Split seed", tickvals=list(range(42, 52)))
        chart(fig, "random_comparison")
        st.caption(f"Random split mean ± sample SD: {random[metric].mean():.4f} ± {random[metric].std(ddof=1):.4f}. This is not a confidence interval; the test dates and return distribution change across splits.")
    with st.expander("Saved experiment table and timing audit"):
        data_table(q[["plan_name", "feature_mode", "n_test", metric]])
        audit = dl.table("split_audit")
        plan = "time" if mode == "Chronological" else f"random_{seed}"
        data_table(audit.loc[audit.plan == plan])
    st.caption("Source: Notebook 07 · validation_experiments/20261123_220656_137184. Main-classification results on 449 samples belong to a separate experiment.")


def ablation():
    section("More features, measured trade-offs", "A paired comparison: the same 449 test dates, XGBoost depth 1, min_child_weight 20.")
    f = dl.table("classification_comparison")
    f["Model"] = ["A · 6 price features", "B · 6 price + 5 cross-market"]
    choice = st.radio("Feature set", ["Arm A", "Arm B", "Compare A and B"], index=2, horizontal=True)
    metric = st.selectbox("Evaluation metric", ["roc_auc", "ap", "accuracy", "balanced_accuracy", "f1"], format_func=lambda x: {"roc_auc": "ROC-AUC", "ap": "Average precision", "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy", "f1": "F1-score"}[x])
    shown = f if choice.startswith("Compare") else f.iloc[[0 if choice == "Arm A" else 1]]
    fig = bar(shown, "Model", metric)
    if metric in ["roc_auc", "ap"]:
        fig.add_hline(y=0.5 if metric == "roc_auc" else f.positive_rate.iloc[0], line_dash="dot", line_color="#9CAAB9", annotation_text="Random ranking reference")
    chart(fig, "ablation")
    a, b = f.iloc[0], f.iloc[1]
    kpis([("Δ ROC-AUC", f"{b.roc_auc-a.roc_auc:+.4f}", "B minus A"),
          ("Δ Average precision", f"{b.ap-a.ap:+.4f}", "B minus A"),
          ("Δ F1-score", f"{b.f1-a.f1:+.4f}", "At each arm's validation threshold")])
    insight("The improvement is metric-dependent", "Cross-market inputs improve ROC-AUC, balanced accuracy and F1 in this paired holdout, while average precision decreases slightly. These are observed differences, not significance estimates.")
    st.dataframe(f[["Model", "n_test", "roc_auc", "ap", "accuracy", "balanced_accuracy", "f1", "threshold"]].style.format({k: "{:.4f}" for k in ["roc_auc", "ap", "accuracy", "balanced_accuracy", "f1", "threshold"]}), hide_index=True, width="stretch")
    with st.expander("Which features were actually tested?", expanded=True):
        a, b = st.columns(2)
        a.markdown("**Arm A · price history**\n\n" + "\n".join(f"- `{x}`" for x in dl.ORIGINAL))
        b.markdown("**Arm B · additional cross-market inputs**\n\n" + "\n".join(f"- `{x}`" for x in dl.MARKET))
        st.caption("The 14 EDA features are a separate analysis set. No saved results exist for arbitrary feature subsets. The 2009 start also reflects an explicit date filter in code and complete-case alignment, not only external data coverage.")
    st.caption("External features use assumed availability delays: one calendar day, or seven days for early Treasury observations, with at most seven-day forward filling. These are modeling assumptions, not verified release timestamps.")


def thresholds():
    section("One score. Different decisions.", "Change the decision threshold without changing the underlying model or test set.")
    valid, errors = dl.available_predictions()
    models = [key for key in valid if dl.MODEL_SPECS[key]["kind"] == "probability"]
    for key, msg in errors.items():
        st.warning(f"{key}: {msg}")
    if not models:
        insight("Original probability files are required", "The repository includes summary scores, not the per-date probabilities needed to recompute a confusion matrix. Add the original Class A/B test_predictions.csv files using the bundled importer. No replacement probabilities are generated.")
        st.slider("Probability threshold · awaiting original predictions", 0.0, 1.0, 0.5, disabled=True)
        f = dl.table("classification_comparison")
        f["Model"] = ["Class A", "Class B"]
        data_table(f[["Model", "n_test", "threshold", "accuracy", "balanced_accuracy", "f1", "roc_auc", "ap"]])
        st.caption("These are fixed saved metrics at validation-selected thresholds, not results of the disabled slider.")
        return
    key = st.selectbox("Classification model", models, format_func=lambda k: dl.MODEL_SPECS[k]["label"])
    spec, f = dl.MODEL_SPECS[key], valid[key]
    widget = f"threshold_{key}"
    if st.button("Reset to validation-selected threshold"):
        st.session_state[widget] = spec["threshold"]
    threshold = st.slider("Decision threshold", 0.0, 1.0, spec["threshold"], step=0.001, format="%.4f", key=widget)
    m = classification_metrics(f.target_class, f.prediction, threshold)
    kpis([(label, fmt(m[name], "pct"), "Fixed test set") for label, name in [("Accuracy", "accuracy"), ("Balanced accuracy", "balanced_accuracy"), ("Precision", "precision"), ("Recall", "recall")]])
    left, right = st.columns(2)
    with left:
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        fig = go.Figure(go.Heatmap(z=cm, x=["Predicted 0", "Predicted 1"], y=["Actual 0", "Actual 1"], colorscale="Blues", texttemplate="%{z:d}", showscale=False))
        style(fig, 310).update_yaxes(autorange="reversed")
        chart(fig, "confusion")
    with right:
        kpis([("F1-score", fmt(m["f1"]), "Precision / recall balance"), ("Positive signals", f"{m['signals']} / {m['n']}", "Signals are not executed trades")])
        st.markdown(f"**ROC-AUC: {m['roc_auc']:.4f} · AP: {m['ap']:.4f}**")
        st.caption("These score-based metrics are invariant to the slider. Undefined ratios display N/A rather than an invented zero.")
    grid = np.linspace(0, 1, 101)
    sweep = pd.DataFrame([{"Threshold": t, **classification_metrics(f.target_class, f.prediction, t)} for t in grid])
    fig = go.Figure()
    for col, label in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("balanced_accuracy", "Balanced accuracy")]:
        fig.add_trace(go.Scatter(x=sweep.Threshold, y=sweep[col], name=label))
    fig.add_vline(x=threshold, line_dash="dot")
    chart(style(fig, 340, "Metric"), "threshold_sweep")
    st.caption("This is post-hoc sensitivity analysis on previously examined test data. The application does not choose an optimal test threshold.")


def regimes():
    section("Performance across market states", "Notebook 09 · frozen three-cluster KMeans · training cutoff 2020-11-11")
    a, b, c = st.columns([1.5, 1, 1])
    period = a.selectbox("Evaluation window", ["common_dates_posthoc", "original_test"], format_func=lambda x: "Common dates · post-hoc (449)" if x.startswith("common") else "Original test windows")
    state = b.selectbox("Market state", ["Bull", "Sideways", "Bear"])
    task = c.selectbox("Task", ["classification", "regression"], format_func=str.title)
    p = dl.table("prediction_by_state")
    q = p.loc[(p.period == period) & (p.state == state) & (p.task == task)].copy()
    metric = "roc_auc" if task == "classification" else "rmse_bp"
    q[metric] = pd.to_numeric(q[metric], errors="coerce")
    n = int(q.n.iloc[0]) if len(q) else 0
    if n < 20:
        insight("Too few observations for a stable comparison", f"This state has {n} samples in the selected cohort. Notebook 09 suppresses metrics below 20 observations; those values remain N/A here.")
    if q[metric].notna().any():
        chart(bar(q.dropna(subset=[metric]), "model", metric), "state_prediction")
    cols = ["model", "n", "class_0", "class_1", "roc_auc", "ap", "accuracy", "balanced_accuracy", "f1", "note"] if task == "classification" else ["model", "n", "mae_bp", "rmse_bp", "r2", "direction_accuracy", "note"]
    data_table(q[cols])
    section("Trading attribution", "Saved 5 bps results · returns attributed to the selected state on the full timeline")
    t = dl.table("trading_by_state")
    t = t.loc[(t.period == period) & (t.state == state)].copy()
    picks = st.multiselect("Strategies", sorted(t.strategy.unique()), default=["Buy hold", "DDQN vote", "MLP"], key="regime_strategies")
    t = t.loc[t.strategy.isin(picks)]
    data_table(t[["strategy", "timeline_n", "n", "total_return", "max_drawdown", "sharpe", "note"]])
    st.caption("Non-selected states contribute zero attributed return; dates are not stitched together. Common-date attribution crops existing histories and does not reset initial positions or fees. It is not a new, fair-start regime-timing backtest.")
    left, right = st.columns(2)
    with left:
        section("State persistence")
        matrix = dl.table("transition_matrix").set_index("state")
        chart(heatmap(matrix, 0, 1, percent=True, height=310), "state_transitions")
    with right:
        section("State duration")
        duration = dl.table("state_duration")
        chart(bar(duration, "state", "mean", height=310), "state_duration")
        st.caption("Mean consecutive sessions · full historical state sequence")
    with st.expander("State definitions and historical timeline"):
        st.markdown("Nine historical features describe momentum, trend, volatility, drawdown, volume and range. Scaling and KMeans are fitted through 2020-11-11. Clusters are named by training-period mean 60-day momentum; these are relative statistical states, not forecasts of future markets.")
        data_table(dl.table("training_state_profile"))
        try:
            states = dl.optional_states()
            if states is None:
                st.image(str(dl.asset_path("img_timeline_profiles")), width="stretch")
                st.caption("Original static timeline. Register the original states.csv to enable per-date hover and zoom; no clustering is refitted.")
            else:
                q = states.merge(dl.prices()[["close"]].reset_index(), on="signal_date", how="inner")
                fig = px.scatter(q, x="signal_date", y="close", color="state", color_discrete_map=STATE_COLORS)
                fig.update_traces(marker_size=3)
                chart(style(fig, 400, "Closing index points"), "state_timeline")
        except ValueError as exc:
            st.error(str(exc))
    st.caption("Source: fusion/09_regime/20261124_151855_395553. Original-test results may cover different model windows; common-date rows use 449 shared signal dates.")


header("02 / Trustworthy Financial AI", "Interrogate the experiment.", "See how timing, features, decision thresholds, and market conditions change the interpretation of a model's results.")
tabs = st.tabs(["Data Leakage", "Feature Ablation", "Model Threshold", "Market Regimes"])
for tab, render in zip(tabs, [leakage, ablation, thresholds, regimes]):
    with tab:
        render()
