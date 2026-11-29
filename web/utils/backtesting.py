"""Long/cash accounting adapted from Notebook 08, with a cash ledger.

Predictions are historical inputs. No fitting, optimization, or live orders.
Fees are charged on portfolio value at each execution; terminal liquidation is
included. Consecutive held sessions incur no additional transaction fees.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from utils.metrics import portfolio_metrics


def backtest(frame, positions, initial_capital=10000.0, fee_bps=5.0):
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("Initial capital must be positive and finite.")
    if not np.isfinite(fee_bps) or not 0 <= fee_bps < 10000:
        raise ValueError("Single-side fee must be between 0 and 10,000 bps (exclusive).")
    needed = ["signal_date", "trade_date", "settle_date", "target_return", "entry_open", "exit_open"]
    if not set(needed).issubset(frame.columns) or frame.empty:
        raise ValueError("A nonempty table of dated, complete open-to-open intervals is required.")
    f = frame[needed].copy().reset_index(drop=True)
    for col in needed[:3]:
        f[col] = pd.to_datetime(f[col])
    if f[needed[:3]].isna().any().any() or not f.signal_date.is_monotonic_increasing or f.signal_date.duplicated().any():
        raise ValueError("Signal dates must be unique and sorted; all dates must be present.")
    if not ((f.signal_date < f.trade_date) & (f.trade_date < f.settle_date)).all():
        raise ValueError("Required timing: signal < entry < settlement.")
    if len(f) > 1 and (f.trade_date.iloc[1:].to_numpy() < f.settle_date.iloc[:-1].to_numpy()).any():
        raise ValueError("Overlapping holding intervals are not allowed.")
    numeric = f[["target_return", "entry_open", "exit_open"]].to_numpy(float)
    if not np.isfinite(numeric).all() or (numeric[:, 1:] <= 0).any():
        raise ValueError("Returns and positive open prices must be finite.")
    if not np.allclose(f.target_return, f.exit_open / f.entry_open - 1, atol=1e-12, rtol=0):
        raise ValueError("Targets do not match entry and exit open prices.")
    p = np.asarray(positions, dtype=float)
    if p.shape != (len(f),) or not np.isin(p, [0.0, 1.0]).all():
        raise ValueError("One long/cash position (0 or 1) is required per interval.")
    fee = fee_bps / 10000
    capital, previous, basis, entry_signal = float(initial_capital), 0, None, None
    values, costs, net, ledger = [], [], [], []
    for i, row in enumerate(f.itertuples(index=False)):
        start, cost_today = capital, 0.0
        desired = int(p[i])
        if desired != previous:
            charged = capital * fee
            capital -= charged
            cost_today += charged
            pnl = np.nan
            if desired:
                basis, entry_signal = start, row.signal_date
            else:
                pnl = capital - basis
            ledger.append({"signal_date": row.signal_date, "execution_date": row.trade_date,
                           "action": "Buy" if desired else "Sell", "index_open": row.entry_open,
                           "fee": charged, "portfolio_after_fee": capital,
                           "net_pnl": pnl, "entry_signal": entry_signal,
                           "reason": "Signal"})
            if not desired:
                basis = entry_signal = None
        capital *= 1 + desired * row.target_return
        gap_after = i + 1 < len(f) and row.settle_date != f.trade_date.iloc[i + 1]
        terminal = i == len(f) - 1
        if desired and (gap_after or terminal):
            charged = capital * fee
            capital -= charged
            cost_today += charged
            ledger.append({"signal_date": pd.NaT, "execution_date": row.settle_date,
                           "action": "Sell", "index_open": row.exit_open, "fee": charged,
                           "portfolio_after_fee": capital, "net_pnl": capital - basis,
                           "entry_signal": entry_signal,
                           "reason": "End of window" if terminal else "Missing interval"})
            previous, basis, entry_signal = 0, None, None
        else:
            previous = desired
        values.append(capital)
        costs.append(cost_today)
        net.append(capital / start - 1)
    f["position"], f["portfolio_value"], f["net_return"] = p, values, net
    f["transaction_cost"] = costs
    f["equity"] = f.portfolio_value / initial_capital
    f["drawdown"] = f.portfolio_value / np.maximum.accumulate(np.r_[initial_capital, values])[1:] - 1
    ledger = pd.DataFrame(ledger, columns=["signal_date", "execution_date", "action", "index_open",
                                         "fee", "portfolio_after_fee", "net_pnl", "entry_signal", "reason"])
    metrics = portfolio_metrics(f, ledger, initial_capital)
    # Sparse paths remain computable, but do not pretend compressed observations are daily.
    if len(f) > 1 and (f.trade_date.iloc[1:].to_numpy() != f.settle_date.iloc[:-1].to_numpy()).any():
        metrics["Sharpe Ratio"] = np.nan
    return {"history": f, "ledger": ledger, "metrics": metrics}


def select_window(intervals, start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start >= end:
        raise ValueError("The end date must be after the start date.")
    f = intervals.loc[(intervals.trade_date >= start) & (intervals.settle_date <= end)].copy()
    if f.empty:
        raise ValueError("The selected dates contain no complete holding interval.")
    return f
