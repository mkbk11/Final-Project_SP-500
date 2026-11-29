"""Metrics with explicit units and undefined-value handling. No model fitting."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def classification_metrics(y, probabilities, threshold=0.5):
    y = np.asarray(y)
    p = np.asarray(probabilities, dtype=float)
    if not len(y) or y.shape != p.shape or y.ndim != 1:
        raise ValueError("Labels and probabilities must be nonempty, matching vectors.")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected binary labels and finite probabilities in [0, 1].")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Probability threshold must be in [0, 1].")
    d = p >= threshold
    tn = int(((y == 0) & ~d).sum())
    fp = int(((y == 0) & d).sum())
    fn = int(((y == 1) & ~d).sum())
    tp = int(((y == 1) & d).sum())
    both = len(np.unique(y)) == 2
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    return {
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": ((tp / (tp + fn) + tn / (tn + fp)) / 2) if both else np.nan,
        "precision": precision, "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
        "roc_auc": roc_auc_score(y, p) if both else np.nan,
        "ap": average_precision_score(y, p) if both else np.nan,
        "signals": int(d.sum()), "n": len(y), "positive_rate": float(y.mean()),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def portfolio_metrics(history, ledger, initial_capital):
    """CAGR uses calendar time; Sharpe retains Notebook 08's 252-session convention."""
    r = history.net_return.to_numpy()
    final = float(history.portfolio_value.iloc[-1])
    days = (history.settle_date.iloc[-1] - history.trade_date.iloc[0]).days
    std = np.std(r, ddof=1) if len(r) > 1 else np.nan
    exits = ledger.loc[ledger.action == "Sell"] if len(ledger) else ledger
    completed = exits.net_pnl.dropna() if "net_pnl" in exits else []
    return {
        "Initial Capital": float(initial_capital), "Final Portfolio Value": final,
        "Total Return": final / initial_capital - 1,
        "Annualized Return": (final / initial_capital) ** (365.25 / days) - 1 if days > 0 else np.nan,
        "Sharpe Ratio": float(np.sqrt(252) * r.mean() / std) if std > 0 else np.nan,
        "Maximum Drawdown": float(-history.drawdown.min()),
        "Win Rate": float(np.mean(np.asarray(completed) > 0)) if len(completed) else np.nan,
        "Number of Trades": len(ledger), "Completed Round Trips": len(completed),
        "Transaction Costs": float(history.transaction_cost.sum()),
        "Exposure": float(history.position.mean()), "Sessions": len(history),
    }
