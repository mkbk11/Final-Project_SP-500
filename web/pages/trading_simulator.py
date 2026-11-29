"""Historical backtesting and separate, immutable published experiment results."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from utils.zh import st

from utils import data_loader as dl
from utils.backtesting import backtest, select_window
from utils.visualization import BLUE, NAVY, PALETTE, RED, TEAL, chart, data_table, download, fmt, header, insight, kpis, section, style


@st.cache_data(show_spinner=False)
def run_comparison(frame, selected, predictions, thresholds, capital, fee):
    results = {}
    for key in selected:
        if key == "buy_hold":
            positions = np.ones(len(frame))
            name = "Buy & Hold"
        else:
            p = predictions[key].set_index("signal_date").prediction.reindex(frame.signal_date).to_numpy()
            spec = dl.MODEL_SPECS[key]
            if spec["kind"] == "position": positions = p
            elif spec["kind"] == "probability": positions = p >= thresholds[key]
            else: positions = p > thresholds[key]
            name = spec["label"]
        results[name] = backtest(frame, positions, capital, fee)
    return results


def render_interactive():
    predictions, errors = dl.available_predictions()
    names = {"buy_hold": "Buy & Hold", **{k: dl.MODEL_SPECS[k]["label"] for k in predictions}}
    base = dl.test_intervals()
    summary_slot = st.container()
    if not predictions:
        st.caption("LIVE BACKTEST · Buy & Hold is ready. Model strategies require original per-date predictions; existing model comparisons are in Saved strategy results.")
    for key, error in errors.items():
        st.error(f"{dl.MODEL_SPECS[key]['label']}: {error}")
    selected = st.multiselect("Strategies to compare", list(names), default=["buy_hold"], format_func=names.get, key="strategies")
    common = base.copy()
    for key in selected:
        if key != "buy_hold":
            common = common.loc[common.signal_date.isin(predictions[key].signal_date)]
    if common.empty or not selected:
        st.info("Select at least one strategy with overlapping test dates.")
        return
    lo, hi = common.trade_date.min().date(), common.settle_date.max().date()
    with st.form("backtest_controls"):
        a, b, c, d = st.columns([1, 1, 1, 1])
        capital = a.number_input("Initial capital (USD)", min_value=100.0, max_value=1e9, value=10000.0, step=1000.0)
        start = b.date_input("First entry on / after", value=lo, min_value=lo, max_value=hi, key="entry_date")
        end = c.date_input("Final settlement on / before", value=hi, min_value=lo, max_value=hi, key="settlement_date")
        fee = d.number_input("Single-side fee (bps)", min_value=0.0, max_value=100.0, value=5.0, step=1.0)
        thresholds = {}
        for key in selected:
            if key == "buy_hold" or dl.MODEL_SPECS[key]["kind"] == "position": continue
            spec = dl.MODEL_SPECS[key]
            if spec["kind"] == "probability":
                thresholds[key] = st.slider(f"{spec['label']} · probability threshold", 0.0, 1.0, spec["threshold"], step=0.001, format="%.4f", key=f"bt_{key}")
            else:
                thresholds[key] = st.number_input(f"{spec['label']} · predicted return threshold (bps)", min_value=-500.0, max_value=500.0, value=20.0, step=1.0, key=f"bt_{key}") / 10000
        submitted = st.form_submit_button("Run Backtest", type="primary", width="stretch")
    if "ddqn" in selected:
        st.caption("DDQN replays the saved position path on its full original test interval. Changing fees does not retrain or adapt the policy. Arbitrary fresh-start DDQN subperiods are not supported by a position file alone.")
    registry = dl.optional_config().get("models", {})
    request = {"selected": selected, "capital": capital, "start": str(start), "end": str(end), "fee": fee,
               "thresholds": thresholds,
               "source_hashes": {key: registry.get(key, {}).get("sha256", "bundled_market") for key in selected}}
    if submitted or "bt_result" not in st.session_state:
        try:
            frame = select_window(common, start, end)
            if len(frame) > 1 and not np.array_equal(frame.trade_date.iloc[1:].to_numpy(), frame.settle_date.iloc[:-1].to_numpy()):
                raise ValueError("The common window has missing intervals. Select a contiguous window; missing predictions are never filled.")
            if "ddqn" in selected and not frame.signal_date.reset_index(drop=True).equals(predictions["ddqn"].signal_date.reset_index(drop=True)):
                raise ValueError("Saved DDQN replay requires its full 752-session original window. Remove DDQN to compare shorter windows.")
            with st.spinner("Calculating historical portfolio paths…"):
                result = run_comparison(frame, selected, predictions, thresholds, capital, fee)
            st.session_state.bt_result = (request, result)
        except ValueError as exc:
            st.error(str(exc))
            return
    applied, results = st.session_state.bt_result
    if request != applied:
        st.info("Settings changed. The results below still use the last completed run; click Run Backtest to apply changes.")
    first = next(iter(results.values()))["history"]
    st.caption(f"APPLIED RUN  ·  {first.trade_date.iloc[0]:%Y-%m-%d} → {first.settle_date.iloc[-1]:%Y-%m-%d}  ·  {len(first):,} holding intervals  ·  {applied['fee']:g} bps per side  ·  all strategies start in cash")
    focus = st.selectbox("Inspect strategy", list(results), key="inspect_strategy")
    result = results[focus]
    m = result["metrics"]
    with summary_slot:
        kpis([
            ("Final portfolio", fmt(m["Final Portfolio Value"], "money"), f"{focus} · Initial {fmt(m['Initial Capital'], 'money')}"),
            ("Total return", fmt(m["Total Return"], "pct"), "After entry and exit fees", "positive" if m["Total Return"] >= 0 else "negative"),
            ("Annualized return", fmt(m["Annualized Return"], "pct"), "CAGR · actual calendar days"),
            ("Maximum drawdown", fmt(m["Maximum Drawdown"], "pct"), "Includes the initial capital", "negative"),
        ])
    mode = st.radio("Chart measure", ["Portfolio value", "Cumulative return"], horizontal=True, label_visibility="collapsed")
    fig = go.Figure()
    for i, (name, r) in enumerate(results.items()):
        h = r["history"]
        values = h.portfolio_value if mode == "Portfolio value" else h.equity - 1
        initial = applied["capital"] if mode == "Portfolio value" else 0
        fig.add_trace(go.Scatter(x=[h.trade_date.iloc[0], *h.settle_date], y=[initial, *values], name=name,
                                 line=dict(color=PALETTE[i % len(PALETTE)], width=2.4)))
    style(fig, 425, "Portfolio value (USD)" if mode == "Portfolio value" else "Net cumulative return")
    if mode != "Portfolio value": fig.update_yaxes(tickformat=".0%")
    chart(fig, "equity")
    left, right = st.columns(2)
    with left:
        section("Drawdown")
        fig = go.Figure()
        for i, (name, r) in enumerate(results.items()):
            h = r["history"]
            fig.add_trace(go.Scatter(x=[h.trade_date.iloc[0], *h.settle_date], y=[0, *h.drawdown], name=name,
                                     line=dict(color=PALETTE[i % len(PALETTE)], width=1.8)))
        style(fig, 340, "Drawdown").update_yaxes(tickformat=".0%")
        chart(fig, "drawdown")
    with right:
        section("Execution signals", "Index opens · markers show execution dates, not signal dates")
        h, ledger = result["history"], result["ledger"]
        fig = go.Figure(go.Scatter(x=[h.trade_date.iloc[0], *h.settle_date], y=[h.entry_open.iloc[0], *h.exit_open], name="Open index", line=dict(color=NAVY, width=1.6)))
        for action, symbol, color in [("Buy", "triangle-up", TEAL), ("Sell", "triangle-down", RED)]:
            q = ledger.loc[ledger.action == action]
            fig.add_trace(go.Scatter(x=q.execution_date, y=q.index_open, mode="markers", name=action,
                                     customdata=q[["signal_date", "fee", "reason"]].astype(str),
                                     hovertemplate="%{x|%Y-%m-%d}<br>Open %{y:,.3f}<br>Signal %{customdata[0]}<br>Fee $%{customdata[1]}<br>%{customdata[2]}<extra></extra>",
                                     marker=dict(symbol=symbol, color=color, size=10)))
        chart(style(fig, 340, "S&P 500 index points"), "signals")
    section("Strategy comparison")
    summary = pd.DataFrame([{"Strategy": name, **r["metrics"]} for name, r in results.items()])
    formatting = {k: "{:.2%}" for k in ["Total Return", "Annualized Return", "Maximum Drawdown", "Win Rate", "Exposure"]}
    formatting.update({k: "${:,.2f}" for k in ["Initial Capital", "Final Portfolio Value", "Transaction Costs"]})
    formatting["Sharpe Ratio"] = "{:.3f}"
    st.dataframe(summary.style.format(formatting, na_rep="N/A"), hide_index=True, width="stretch")
    download(summary, "backtest_comparison.csv")
    ledger_tab, daily_tab, method_tab = st.tabs(["Trade ledger", "Daily portfolio", "Method & data availability"])
    with ledger_tab:
        st.caption(f"{focus} · {m['Number of Trades']} single-side executions · {m['Completed Round Trips']} completed round trips. Win rate is based on completed, fee-adjusted round trips.")
        data_table(result["ledger"])
        download(result["ledger"], "trade_ledger.csv")
    with daily_tab:
        data_table(result["history"])
        download(result["history"], "daily_portfolio.csv")
    with method_tab:
        st.markdown("**Timing:** close-of-day signal → next-session open entry → following-session open settlement. Consecutive long signals keep the position. The final position is liquidated. Cash earns zero; positions are long or cash, with fractional exposure and no leverage.")
        st.markdown("**Metrics:** Sharpe uses 252 sessions, sample standard deviation and zero risk-free rate. CAGR uses elapsed calendar days. Fees are deducted on actual portfolio value at each execution. Zero-variance Sharpe and undefined ratios display N/A. Drawdowns are sampled at settlement opens; intraday drawdowns are not measured.")
        st.markdown("**Evaluation:** date and threshold changes are exploratory analyses of previously examined test data. No threshold is optimized on the test set. No slippage, dividends, cash interest, or market impact are modeled.")
        data_table(pd.DataFrame([{"Model": spec["label"], "Input": spec["kind"], "Status": "Ready" if key in predictions else "Original per-date artifact required"} for key, spec in dl.MODEL_SPECS.items()]))
        st.caption("To add original artifacts without retraining, follow web/README.md. The importer validates date alignment, labels, units, and file hashes.")


def render_saved():
    insight("Saved experiment results", "These are the original reported outcomes. Controls here select saved rows; they do not rerun models. Classification and regression/DDQN use different test windows and are shown separately.")
    a, b = st.columns([2, 1])
    cohort = a.radio("Test cohort", ["Regression & DDQN · 752 sessions", "Classification · 449 sessions"], horizontal=True)
    fee = b.selectbox("Saved single-side cost (bps)", [0, 3, 5, 10, 20], index=2)
    f = dl.table("cost_sensitivity")
    f = f.loc[f.cost_bps == fee].copy()
    class_group = cohort.startswith("Classification")
    f = f.loc[f.strategy.str.startswith("Class") == class_group]
    defaults = ["Class A", "Class B"] if class_group else ["Buy hold", "Regression XGB", "Ridge", "MLP", "DDQN vote"]
    choices = st.multiselect("Saved strategies", f.strategy.tolist(), default=defaults, key=f"saved_strategy_selection_{class_group}")
    f = f.loc[f.strategy.isin(choices)]
    st.caption("Signal dates: 2025-01-29 → 2026-11-10" if class_group else "Signal dates: 2023-11-10 → 2026-11-10 · executions: 2023-11-13 → 2026-11-12")
    if not f.empty:
        fig = go.Figure(go.Bar(x=f.strategy, y=f.total_return, marker_color=[TEAL if x >= 0 else RED for x in f.total_return], text=[f"{x:.2%}" for x in f.total_return], textposition="outside"))
        style(fig, 370, "Saved net return").update_yaxes(tickformat=".0%")
        chart(fig, "saved_return")
        st.dataframe(f[["strategy", "n", "total_return", "max_drawdown", "sharpe", "trades", "holding_time_fraction"]].style.format({"total_return": "{:.2%}", "max_drawdown": "{:.2%}", "sharpe": "{:.3f}", "holding_time_fraction": "{:.2%}"}), hide_index=True, width="stretch")
    section("Transaction cost sensitivity", "Only the five saved fee levels are plotted; connecting lines are visual guides, not additional experiments.")
    fig = go.Figure()
    all_costs = dl.table("cost_sensitivity")
    for i, name in enumerate(choices):
        q = all_costs.loc[all_costs.strategy == name]
        fig.add_trace(go.Scatter(x=q.cost_bps, y=q.total_return, name=name, mode="lines+markers", line=dict(color=PALETTE[i % len(PALETTE)])))
    style(fig, 350, "Net return").update_yaxes(tickformat=".0%")
    fig.update_xaxes(title="Single-side transaction fee (bps)", tickvals=[0, 3, 5, 10, 20])
    chart(fig, "cost_sensitivity")
    if not class_group:
        insight("Performance depends on exposure and costs", "At 5 bps, DDQN vote returns 93.00% versus 71.18% for Buy & Hold. At 20 bps the saved outcomes are 70.64% and 70.67%. MLP's 24.79% return comes from only 10 held sessions; its 0.05% drawdown is not evidence of broad market stability.")
        with st.expander("DDQN seeds and original multi-window chart"):
            data_table(dl.table("ddqn_seed_metrics"))
            st.caption("Original figure: Class A/B start later than the other strategies. This is a historical record, not a matched-window ranking. The image does not change with the controls above.")
            st.image(str(dl.asset_path("img_equity_drawdown")), width="stretch")
    st.caption(f"Source: {dl.manifest()['assets']['trading_metrics']['path']} · Original strategy counts are single-side executions.")


header("01 / Quantitative Trading", "Historical decisions. Measurable outcomes.", "Explore execution timing, portfolio growth, and the cost of trading on the project's held-out market history.")
live, saved = st.tabs(["Interactive backtest", "Saved strategy results"])
with live:
    render_interactive()
with saved:
    render_saved()
