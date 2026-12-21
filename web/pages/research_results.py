"""Nine research chapters: purpose, method, evidence, interpretation, provenance."""
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from utils.zh import st, zh

from utils import data_loader as dl
from utils.visualization import NAVY, PALETTE, bar, chart, data_table, download, header, heatmap, insight, kpis, section, style

STAGES = ["01 · Data Preprocessing", "02 · Feature Engineering", "03 · Exploratory Data Analysis",
          "04 · Classification", "05 · Regression", "06 · Model Comparison",
          "07 · Validation Experiments", "08 · Trading Evaluation", "09 · Market Regime Analysis"]


def source(*keys):
    st.caption("EVIDENCE · " + " · ".join(f"[{key.replace('_', ' ')}]({dl.source_url(key)})" for key in keys))


def preprocessing():
    insight("Research question", "Is the historical market series complete and suitable for chronological analysis?")
    bars = dl.prices()
    quality = json.loads(dl.asset_path("data_quality").read_text())
    kpis([("Market sessions", f"{quality['rows']:,}", "1996-11-13 → 2026-11-12"),
          ("Missing sessions", str(len(quality["missing_sessions"])), "Compared with the trading calendar"),
          ("Duplicate rows", str(quality["duplicate_rows"]), "Unique, ordered dates"),
          ("Volume anomalies", str(quality["nonpositive_volume_rows"]), "Zero volume converted to missing")])
    section("Thirty years of market history", "Full-sample closing index · this is not the open-to-open trading equity curve")
    fig = go.Figure(go.Scatter(x=bars.index, y=bars.close, line=dict(color=NAVY, width=1.7), name="Close index"))
    fig.update_xaxes(rangeslider_visible=True)
    chart(style(fig, 440, "S&P 500 closing index points"), "research_price")
    st.markdown("**Method.** Convert timestamps to New York trading dates, verify uniqueness and market sessions, retain three-decimal OHLC precision, and treat the zero volume observation on 2023-05-24 as missing. Price observations are retained.")
    a, b = st.columns(2)
    with a:
        section("Source fields")
        data_table(pd.DataFrame({"Field": ["timestamp", "open / high / low / close", "volume", "date"], "Meaning": ["Unix market timestamp", "Index points", "Reported market volume", "New York session date"]}))
    with b:
        section("Initial raw-data partition")
        data_table(pd.DataFrame({"Split": ["Train", "Validation", "Test"], "Rows": [6037, 755, 755], "First date": ["1996-11-13", "2020-11-09", "2023-11-09"], "Last date": ["2020-11-06", "2023-11-08", "2026-11-12"]}))
    st.caption("These raw partitions differ from the effective EDA and model samples after rolling windows and boundary handling.")
    with st.expander("Original distribution and correlation figures"):
        st.image(str(dl.asset_path("img_raw_distributions")), width="stretch")
        st.image(str(dl.asset_path("img_raw_correlations")), width="stretch")
    source("raw_prices", "data_quality")


FEATURE_ROWS = [
    ("return_1d", "Original price", "Close / close[-1] − 1", "Return"),
    ("return_5d", "Original price", "Close / close[-5] − 1", "Return"),
    ("return_20d", "Original price", "Close / close[-20] − 1", "Return"),
    ("volatility_20d", "Original price", "20-session sample SD of daily returns", "Return"),
    ("intraday_return", "Original price", "Close / open − 1", "Return"),
    ("intraday_range", "Original price", "(High − low) / open", "Ratio"),
    ("close_vs_sma20", "Additional EDA", "Close / SMA20 − 1", "Ratio"),
    ("sma5_vs_sma20", "Additional EDA", "SMA5 / SMA20 − 1", "Ratio"),
    ("overnight_return", "Additional EDA", "Open / previous close − 1", "Return"),
    ("close_location", "Additional EDA", "(Close − low) / (high − low)", "Ratio"),
    ("volatility_5d", "Additional EDA", "5-session sample SD of daily returns", "Return"),
    ("avg_intraday_range_20d", "Additional EDA", "20-session mean intraday range", "Ratio"),
    ("volume_change_1d", "Additional EDA", "Volume / previous volume − 1", "Ratio"),
    ("volume_vs_prev20", "Additional EDA", "Volume / mean(previous 20 volumes) − 1", "Ratio"),
    ("vix_close", "Cross-market", "Delayed VIX close", "Index points"),
    ("vix_change", "Cross-market", "Delayed VIX first difference", "Index points"),
    ("treasury_2y_change_bp", "Cross-market", "Delayed 2-year yield difference × 100", "bps"),
    ("dxy_change_pct", "Cross-market", "Delayed DXY percentage change", "Percent"),
    ("wti_change_usd", "Cross-market", "Delayed CL=F close difference", "USD"),
]


def engineering():
    insight("Research question", "How can a close-of-day observation predict the next open-to-open return without using future features?")
    st.latex(r"r_t = \frac{Open_{t+2}}{Open_{t+1}} - 1,\qquad y_t = \mathbb{1}[r_t > 0.002]")
    st.markdown("**Method.** Build backward-looking price features; align external series to their assumed availability dates; remove samples with unavailable model features or incomplete labels. The positive class means a return strictly greater than +0.20%, not simply an upward move.")
    group = st.radio("Feature family", ["Original price", "Additional EDA", "Cross-market"], horizontal=True)
    dictionary = pd.DataFrame(FEATURE_ROWS, columns=["Feature", "Family", "Definition", "Unit"])
    chosen = dictionary.loc[dictionary.Family == group]
    data_table(chosen.drop(columns="Family"))
    feature = st.selectbox("Explore a feature", chosen.Feature.tolist())
    years = st.slider("Historical display years", 1996, 2026, (2018, 2026))
    bars = dl.prices()
    f = dl.features(bars) if group != "Cross-market" else dl.market_features(bars.index, dl.manifest()["source_commit"])
    q = f.loc[(f.index.year >= years[0]) & (f.index.year <= years[1])]
    fig = go.Figure(go.Scatter(x=q.index, y=q[feature], name=feature, line=dict(width=1.4, color=PALETTE[1])))
    chart(style(fig, 340, chosen.set_index("Feature").loc[feature, "Unit"]), "feature_history")
    st.caption("Display filtering happens after computing the historical windows. Cross-market data use the original dxy.json and wti.json inputs, not the newer candidate replacement series.")
    section("Effective model partitions")
    rows = []
    for task in ["classification", "regression"]:
        f, _ = dl.split_assignments(task)
        for name in ["Train", "Validation", "Test"]:
            q = f.loc[f.split == name]
            rows.append({"Task": task.title(), "Split": name, "Samples": len(q), "First signal": q.signal_date.min().date(), "Last signal": q.signal_date.max().date()})
    data_table(pd.DataFrame(rows))
    insight("Three feature sets, three distinct purposes", "EDA examines 14 price/volume features. Classification compares 6 price features against those 6 plus 5 cross-market features. Regression uses the original 6. The classification start in 2009 is an explicit code restriction plus shared complete-case filtering.")
    source("raw_prices", "market_vix_history", "market_dxy", "market_wti")


def eda():
    insight("Research question", "How balanced are the labels, how redundant are the features, and what distributional structure appears in returns?")
    section("Class balance by EDA partition")
    f = dl.table("class_distribution").melt(id_vars="target_class", var_name="Split", value_name="Count")
    f["Class"] = f.target_class.map({0: "Return ≤ +0.20%", 1: "Return > +0.20%"})
    fig = px.bar(f, x="Split", y="Count", color="Class", barmode="stack", color_discrete_sequence=["#A9B9CF", NAVY])
    chart(style(fig, 310, "Samples"), "eda_classes")
    st.caption("EDA pool: 6,035 / 753 / 753 samples. Positive rates are 42.58% / 42.10% / 43.29%. These are not the main-classification model splits.")
    view = st.radio("Explore", ["Feature correlations", "Target correlations", "Yearly behavior", "Return tails & dependence"], horizontal=True)
    if view == "Feature correlations":
        q = dl.table("feature_correlations").set_index("Unnamed: 0")
        chart(heatmap(q, -1, 1, height=620), "eda_correlation")
        insight("Some features carry very similar information", "Training correlations include 0.9755 for one-day and intraday return, and 0.9649 for 20-day volatility and mean intraday range. Correlation identifies redundancy; it does not establish a causal relationship.")
        data_table(dl.table("high_correlations"))
    elif view == "Target correlations":
        q = dl.table("target_correlations").rename(columns={"Unnamed: 0": "Feature"})
        target = st.selectbox("Target", ["target_return", "target_class"])
        chart(bar(q.sort_values(target), "Feature", target, height=410), "eda_target_corr")
        st.caption("Training-period Pearson correlations are small: all absolute values are below 0.077 for return and 0.084 for the class target. This alone does not rule out nonlinear relationships.")
    elif view == "Yearly behavior":
        q = dl.table("yearly_statistics")
        metric = st.selectbox("Annual summary", ["positive_ratio", "mean_return", "return_std", "sample_count"])
        chart(bar(q, "year", metric, percent=metric != "sample_count"), "eda_year")
        data_table(q)
    else:
        tail = dl.table("tail_summary").iloc[0]
        kpis([("Training returns", f"{int(tail['n']):,}", "Regression training period"),
              ("Excess kurtosis", f"{tail.excess_kurtosis:.2f}", "Normal reference: 0"),
              ("Beyond ±3 SD", f"{tail.abs_z_over_3:.2%}", "Normal reference: 0.27%")])
        q = dl.table("acf").rename(columns={"Unnamed: 0": "Lag"})
        fig = go.Figure()
        for col in ["return", "abs_return", "squared_return", "rolling_vol20"]:
            fig.add_trace(go.Scatter(x=q.Lag, y=q[col], name=col.replace("_", " ")))
        style(fig, 360, "Autocorrelation").update_xaxes(title="Lag (sessions)")
        chart(fig, "acf")
        st.caption("Absolute and squared returns reveal persistence different from raw return autocorrelation. Overlapping rolling volatility windows also induce dependence. These descriptive results do not explain a particular model's errors by themselves.")
    source("class_distribution", "feature_correlations", "target_correlations", "tail_summary", "acf")


def classification():
    insight("Research question", "Do five additional cross-market features improve classification on the same historical test samples?")
    f = dl.table("classification_comparison")
    f["Model"] = ["XGBoost A · 6 features", "XGBoost B · 11 features"]
    kpis([("Test samples", str(int(f.n_test.iloc[0])), "2025-01-29 → 2026-11-10 signals"), ("Best observed AUC", f"{f.roc_auc.max():.4f}", "Arm B"),
          ("Positive class", f"{f.positive_rate.iloc[0]:.2%}", "Return > +0.20%"), ("Majority reference", f"{1-f.positive_rate.iloc[0]:.2%}", "Always predict class 0")])
    st.markdown("**Method.** Shared dates and XGBoost settings: depth 1, min_child_weight 20, learning rate 0.03. Validation AUC selects rounds; validation balanced accuracy selects each decision threshold. Test data are used for reporting.")
    metric = st.selectbox("Classification metric", ["roc_auc", "ap", "balanced_accuracy", "accuracy", "f1"])
    chart(bar(f, "Model", metric), "classification_result")
    data_table(f.drop(columns="scenario"))
    insight("A modest ranking signal, with different metric outcomes", "Arm B improves AUC and balanced accuracy, but AP is slightly lower. Both arms' ordinary accuracy is below the 58.35% majority-class reference, illustrating why accuracy alone is inadequate.")
    source("classification_comparison")


def regression():
    insight("Research question", "Can historical price features improve next-open return prediction relative to simple constant forecasts?")
    f = dl.table("mlp_comparison")
    metrics = f.set_index("model")
    kpis([("Test samples", str(int(metrics.loc["MLP", "n"])), "2023-11-10 → 2026-11-10 signals"), ("MLP RMSE", f"{metrics.loc['MLP', 'rmse_bp']:.4f}", "bps · lower is better"),
          ("MLP R²", f"{metrics.loc['MLP', 'r2']:.4f}", "Test-mean reference"), ("Median baseline MAE", f"{metrics.loc['constant_median', 'mae_bp']:.4f}", "bps · lower than all three models")])
    st.markdown("**Method.** XGBoost and Ridge share six price features and dates. XGBoost rounds are selected by validation MAE; Ridge's penalty and the supplemental MLP configuration are selected on validation data. Scalers are fitted on training data only. Notebook 05 trains and reloads the MLP.")
    metric = st.selectbox("Regression metric", ["rmse_bp", "mae_bp", "r2", "direction_accuracy"])
    chart(bar(f, "model", metric), "regression_result")
    data_table(f)
    insight("The lowest RMSE does not imply the lowest MAE", "MLP has the lowest RMSE among the three models, while every model's MAE is higher than the training-median constant benchmark. These results describe this historical holdout, not a guarantee of trading profitability.")
    with st.expander("Why does another table show XGBoost RMSE = 91.9011?"):
        st.markdown("The main regression uses validation **MAE** to select rounds and reports RMSE **92.6746 bps**. Notebook 07 selects rounds by validation **RMSE** and reports **91.9011 bps**. They are separate saved experiments.")
    source("regression_comparison", "mlp_comparison", "mlp_metrics")


def comparison():
    insight("Research question", "Which changes help under the evaluation metric and sample cohort actually used?")
    a, b = st.columns(2)
    with a:
        section("Classification · paired features")
        q = dl.table("metric_differences")
        q = q.loc[q.task == "classification"]
        chart(bar(q, "metric", "delta_final_minus_baseline"), "comparison_class")
        st.caption("Arm B minus Arm A · higher is better · 449 shared samples")
    with b:
        section("Regression · error comparison")
        q = dl.table("mlp_comparison")
        metric = st.radio("Error measure", ["rmse_bp", "mae_bp"], horizontal=True)
        chart(bar(q, "model", metric), "comparison_reg")
        st.caption("752 shared samples · lower is better · units: bps")
    data_table(pd.DataFrame({"Comparison": ["Class A vs Class B", "XGBoost vs Ridge vs MLP", "Clean vs leaked features", "Chronological vs random"],
                            "Held constant": ["449 dates, tree settings", "752 dates, six features", "752 dates, control tree settings", "Retained sample pool, set sizes, tree settings"],
                            "Changes": ["Cross-market feature inputs", "Model and validation selection procedure", "Future-valued input", "Set membership and historical market composition"]}))
    insight("Keep the reference explicit", "Main and control experiments are not interchangeable. MAE/RMSE are errors (lower is better); AUC/AP measure rankings (higher is better). Random-split variation is not a confidence interval for one fixed chronological test.")
    with st.expander("Literature comparison boundaries"):
        st.markdown("The notebook literature tables provide context from different labels, time periods and transaction-cost assumptions. The project's R² uses the test-set mean as its denominator reference; the Chun comparison reports out-of-sample R² against a 20-day moving-mean forecast. They are not the same statistic. No literature model is reproduced by this website.")
    source("metric_differences", "mlp_comparison")


def validation():
    insight("Research question", "How do unavailable future features and non-chronological evaluation change measured performance?")
    f = dl.table("experiment1_metrics")
    left, right = st.columns(2)
    for box, task, metric in [(left, "classification", "roc_auc"), (right, "regression", "rmse_bp")]:
        with box:
            q = f.loc[f.task == task].copy()
            q["Input"] = q.feature_mode.map({"clean": "Historical", "leak": "Future feature added"})
            chart(bar(q, "Input", metric), f"validation_{task}")
    st.markdown("**Method.** Notebook 07 reuses one clean chronological baseline, adds t+1 intraday return for the intentional leakage case, and runs ten random assignments of the retained sample pool. All control classifiers use depth 3 and min_child_weight 5; regression rounds use validation RMSE.")
    q = dl.table("experiment2_metrics")
    task = st.selectbox("Random-split results", ["classification", "regression"], key="research_validation_task")
    metric = "roc_auc" if task == "classification" else "rmse_bp"
    shown = q.loc[q.task == task]
    chart(bar(shown, "plan_name", metric), "validation_random")
    insight("Future inputs create an inflated evaluation", "On identical test dates, the leaked classifier's AUC rises from 0.5644 to 0.9084; regression RMSE falls from 91.9011 to 52.9871 bps. The random-split experiment answers a different question because the historical composition changes.")
    data_table(shown[["plan_name", "n_test", metric]])
    source("experiment1_metrics", "experiment2_metrics", "split_audit")


def trading():
    insight("Research question", "How do forecast scores translate into long/cash decisions after transaction costs?")
    f = dl.table("trading_metrics")
    strategies = f.set_index("strategy")
    vote = strategies.loc["DDQN vote"]
    hold = strategies.loc["Buy hold"]
    kpis([("Buy & Hold", f"{hold.total_return:.2%}", "752 sessions · net of 5 bps per side"), ("DDQN vote", f"{vote.total_return:.2%}", "Same 752-session test interval"),
          ("DDQN drawdown", f"{vote.max_drawdown:.2%}", "Settlement-open observations"), ("DDQN executions", str(int(vote.trades)), "Single-side trades")])
    st.markdown("**Method.** Classification trades at the validation-selected probability threshold. The standard regression strategies trade above a predicted +20 bps; separately saved variants use validation-selected return thresholds. DDQN combines three frozen seeds after validation selection. It uses 5,841 training samples from 1997-08-28 because of the 200-session moving-average window; validation/test remain 751/752.")
    cohort = st.radio("Result cohort", ["752-session regression / DDQN", "449-session classification"], horizontal=True)
    q = f.loc[f.n == (752 if cohort.startswith("752") else 449)]
    chart(bar(q, "strategy", "total_return", percent=True, height=400), "research_trading")
    st.dataframe(q.style.format({"total_return": "{:.2%}", "max_drawdown": "{:.2%}", "sharpe": "{:.3f}", "holding_time_fraction": "{:.2%}", "average_position": "{:.2%}", "add_day_fraction": "{:.2%}"}), hide_index=True, width="stretch")
    insight("The benchmark and exposure matter", "Buy & Hold rises from open index 4,406.66 to 7,550.84: 71.35% gross, 71.18% net, with 19.25% maximum drawdown. MLP holds only 10 sessions. DDQN's three seed returns span 58.49% to 114.63%, so the vote result should be read alongside seed and cost sensitivity.")
    with st.expander("Saved seed variability and original figure"):
        data_table(dl.table("ddqn_seed_metrics"))
        st.caption("Original chart contains different start dates for classification and other strategies. It is not a common-window ranking and does not respond to the cohort selector.")
        st.image(str(dl.asset_path("img_equity_drawdown")), width="stretch")
    source("trading_metrics", "cost_sensitivity", "ddqn_seed_metrics")


def regimes():
    insight("Research question", "Are forecast and trading outcomes similar across historical market states?")
    st.markdown("**Method.** Standardize nine historical market features and fit three-cluster KMeans using data through 2020-11-11. Name clusters by their training-period 60-session momentum. Keep the fitted mapping fixed afterward. This is a diagnostic analysis, not a regime-switching trading policy.")
    q = dl.table("prediction_by_state")
    q = q.loc[(q.period == "common_dates_posthoc") & (q.task == "classification")].copy()
    q["roc_auc"] = pd.to_numeric(q.roc_auc, errors="coerce")
    counts = q.groupby("state").n.first()
    kpis([("Shared test samples", str(int(counts.sum())), "Post-hoc intersection"), ("Bull", str(int(counts["Bull"])), "Most common state"), ("Sideways", str(int(counts["Sideways"])), "Smaller evaluation subset"), ("Bear", str(int(counts["Bear"])), "Metrics suppressed below 20")])
    chart(bar(q.dropna(subset=["roc_auc"]), "state", "roc_auc", color="model"), "research_regimes")
    data_table(q[["model", "state", "n", "roc_auc", "ap", "balanced_accuracy", "note"]])
    left, right = st.columns(2)
    with left:
        chart(heatmap(dl.table("transition_matrix").set_index("state"), 0, 1, True, 320), "research_transition")
    with right:
        chart(bar(dl.table("state_duration"), "state", "mean", height=320), "research_duration")
        st.caption("Mean consecutive sessions · full historical state sequence")
    insight("The market mix limits the comparison", "The shared test window is dominated by the Bull cluster. Eight Bear observations cannot support a stable performance comparison. Saved trading-by-state results attribute returns on a full timeline rather than simulate a new state-filtered strategy.")
    source("prediction_by_state", "trading_by_state", "training_state_profile", "transition_matrix")


header("03 / Research Results", "From market data to evidence.", "Nine connected studies of short-horizon S&P 500 prediction, evaluation design, and historical trading.")
selected = st.selectbox("Research chapter", STAGES, key="research_chapter")
renderers = [preprocessing, engineering, eda, classification, regression, comparison, validation, trading, regimes]
renderers[STAGES.index(selected)]()
if selected[:2] in {"04", "05", "06", "07"}:
    with st.expander("补充实验与跨期验证"):
        source_dir = dl.ROOT / "experiments/ablation"
        summary = source_dir / "summary.csv"
        checks = json.loads((source_dir.parent / "manifest.json").read_text(encoding="utf-8"))
        if dl.source_digest(summary) != checks["experiments/ablation/summary.csv"]:
            st.error("补充实验表与发布版本不一致，请检查实验文件。")
        else:
            records = pd.read_csv(summary, dtype=str)
            if selected[:2] != "06":
                records = records.loc[records["阶段"] == selected[:2]]
            st.caption("每行单独比较。AUC 越高越好，MAE 越低越好。各行样本和时间范围不同。")
            st.dataframe(records.drop(columns=["阶段", "来源"]), hide_index=True, width="stretch")
            for _, row in records.iterrows():
                url = f"{dl.REPOSITORY}/blob/main/experiments/ablation/{row['来源']}"
                st.markdown(f"[{row['补充实验']}]({url}) · {row['样本范围']}")

with st.expander("Research map & reproducibility notes"):
    st.markdown(" → ".join(zh(x).split(" · ")[1] for x in STAGES))
    st.markdown("The website reads frozen saved experiments. Deterministic charts, labels, and split assignments may be reconstructed from the original market data; models are never retrained. Exact source paths and SHA256 fingerprints are recorded in web/data/manifest.json.")
    st.caption("The notebooks, code, and saved outputs can reflect different execution dates. The website fixes its sources explicitly instead of selecting the newest result directory automatically.")
