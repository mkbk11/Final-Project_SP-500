"""Synthetic inputs here are isolated accounting fixtures, never website assets."""
import numpy as np
import pandas as pd
import pytest

from utils import data_loader as dl
from utils.backtesting import backtest, select_window
from utils.metrics import classification_metrics


def fixture_intervals():
    # Known prices with one 10% up move, one flat move, and one 10% down move.
    dates = pd.bdate_range("2020-01-01", periods=5)
    bars = pd.DataFrame({"open": [100., 100., 110., 110., 99.]}, index=dates)
    return dl.intervals(bars)


def test_buy_hold_reproduces_saved_metrics():
    f = dl.test_intervals()
    result = backtest(f, np.ones(len(f)))
    saved = dl.table("trading_metrics").set_index("strategy").loc["Buy hold"]
    for current, old in [("Total Return", "total_return"), ("Maximum Drawdown", "max_drawdown"), ("Sharpe Ratio", "sharpe"), ("Number of Trades", "trades")]:
        assert result["metrics"][current] == pytest.approx(saved[old], abs=1e-10)
    assert f.entry_open.iloc[0] == 4406.66
    assert f.exit_open.iloc[-1] == 7550.84
    assert result["metrics"]["Final Portfolio Value"] == pytest.approx(10000 * (7550.84 / 4406.66) * .9995**2)


def test_costs_on_actual_capital_and_no_daily_reentry():
    f = fixture_intervals()
    r = backtest(f, [1, 1, 1], 1000, 100)
    assert r["metrics"]["Number of Trades"] == 2
    assert r["metrics"]["Completed Round Trips"] == 1
    assert r["metrics"]["Final Portfolio Value"] == pytest.approx(1000 * .99 * .99 * .99)
    assert r["metrics"]["Transaction Costs"] == pytest.approx(10 + (990 * .99) * .01)
    assert r["ledger"].net_pnl.dropna().sum() == pytest.approx(r["metrics"]["Final Portfolio Value"] - 1000)


def test_toggle_costs_and_win_rate_round_trips():
    r = backtest(fixture_intervals(), [1, 0, 1], 1000, 0)
    assert r["metrics"]["Number of Trades"] == 4
    assert r["metrics"]["Completed Round Trips"] == 2
    assert r["metrics"]["Win Rate"] == .5
    assert r["metrics"]["Final Portfolio Value"] == pytest.approx(990)
    assert r["metrics"]["Maximum Drawdown"] == pytest.approx(.1)


def test_initial_cost_is_in_drawdown():
    f = fixture_intervals().iloc[[1]].copy()
    r = backtest(f, [1], 1000, 100)
    assert r["metrics"]["Maximum Drawdown"] == pytest.approx(1 - .99**2)


def test_no_trades_and_scaling():
    f = fixture_intervals()
    flat = backtest(f, [0, 0, 0])
    assert flat["metrics"]["Final Portfolio Value"] == 10000
    assert flat["metrics"]["Transaction Costs"] == 0
    assert np.isnan(flat["metrics"]["Win Rate"])
    assert np.isnan(flat["metrics"]["Sharpe Ratio"])
    x, y = backtest(f, [1, 0, 1], 1000), backtest(f, [1, 0, 1], 2000)
    np.testing.assert_allclose(y["history"].portfolio_value, 2 * x["history"].portfolio_value)
    assert y["metrics"]["Total Return"] == pytest.approx(x["metrics"]["Total Return"])
    assert y["metrics"]["Transaction Costs"] == pytest.approx(2*x["metrics"]["Transaction Costs"])


def test_gaps_liquidate_and_do_not_fake_daily_sharpe():
    r = backtest(fixture_intervals().iloc[[0, 2]], [1, 1])
    assert list(r["ledger"].reason) == ["Signal", "Missing interval", "Signal", "End of window"]
    assert r["metrics"]["Number of Trades"] == 4
    assert np.isnan(r["metrics"]["Sharpe Ratio"])


def test_invalid_dates_labels_and_input_rejected():
    f = fixture_intervals()
    with pytest.raises(ValueError): backtest(f.iloc[::-1], [1, 1, 1])
    with pytest.raises(ValueError): backtest(f, [1, -1, 1])
    with pytest.raises(ValueError): backtest(f, [1, 1, 1], -10)
    with pytest.raises(ValueError): backtest(f, [1, 1, 1], fee_bps=10000)
    altered = f.copy(); altered.loc[0, "target_return"] += .01
    with pytest.raises(ValueError): backtest(altered, [1, 1, 1])
    with pytest.raises(ValueError): select_window(f, "2021-01-01", "2021-01-02")


def test_labels_use_strict_threshold():
    dates = pd.bdate_range("2020-01-01", periods=4)
    f = dl.intervals(pd.DataFrame({"open": [99, 100, 100.2, 100.401]}, index=dates))
    assert f.target_class.tolist() == [0, 1]


def test_threshold_metrics_and_score_invariance():
    y, p = [0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9]
    a, b = classification_metrics(y, p, .5), classification_metrics(y, p, .8)
    assert (a["tn"], a["fp"], a["fn"], a["tp"]) == (1, 1, 1, 1)
    assert a["signals"] == 2 and b["signals"] == 1
    assert a["roc_auc"] == b["roc_auc"] == .75
    assert a["ap"] == b["ap"]
    assert np.isnan(classification_metrics(y, p, 1)["precision"])
    assert np.isnan(classification_metrics([1, 1], [.2, .8])["roc_auc"])


def test_splits_match_saved_experiment_and_boundaries():
    assert dl.asset_integrity() == []
    assert set(dl.table("all_test_metrics").method) == {"Chronological", "Random"}
    for task, counts in [("regression", [6020, 751, 752]), ("classification", [3593, 448, 449])]:
        assigned, boundaries = dl.split_assignments(task)
        for name, n in zip(["Train", "Validation", "Test"], counts):
            assert (assigned.split == name).sum() == n
        assert assigned.loc[assigned.split == "Train", "settle_date"].max() < boundaries["Validation"]
        assert assigned.loc[assigned.split == "Validation", "settle_date"].max() < boundaries["Test"]


def test_random_assignments_reproduce_saved_audit():
    audit = dl.table("split_audit")
    for seed in [42, 51]:
        f, _ = dl.split_assignments(seed=seed)
        rows = audit.loc[audit.plan == f"random_{seed}"].set_index("split")
        train = f.loc[f.split == "Train"]
        for title, key in [("Train", "train"), ("Validation", "val"), ("Test", "test")]:
            q = f.loc[f.split == title]
            assert q.signal_date.is_monotonic_increasing
            assert len(q) == rows.loc[key, "n"]
            assert q.target_class.mean() == pytest.approx(rows.loc[key, "positive_rate"])
        q = f.loc[f.split == "Test"]
        fraction = np.mean([(train.settle_date > d).mean() for d in q.signal_date])
        assert fraction == pytest.approx(rows.loc["test", "mean_future_train_label_fraction"])


def test_features_do_not_change_when_future_rows_removed():
    bars = dl.prices()
    full = dl.features(bars)
    for i in [500, 4000, 7000]:
        truncated = dl.features(bars.iloc[:i+1])
        pd.testing.assert_series_equal(full.iloc[i], truncated.iloc[-1])


def test_prediction_validation_rejects_misalignment_and_wrong_units():
    # Synthetic probability fixture is created in memory, never persisted as a result.
    f = dl.test_intervals("classification").assign(prediction=.5)
    assert len(dl.validate_predictions(f, "class_a")) == 449
    with pytest.raises(ValueError): dl.validate_predictions(f.iloc[:-1], "class_a")
    bad = f.copy(); bad.loc[0, "prediction"] = 1.5
    with pytest.raises(ValueError): dl.validate_predictions(bad, "class_a")
    bad = f.copy(); bad.loc[0, "trade_date"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError): dl.validate_predictions(bad, "class_a")
    bad = f.copy(); bad.loc[0, "target_class"] = 1-bad.loc[0, "target_class"]
    with pytest.raises(ValueError): dl.validate_predictions(bad, "class_a")
