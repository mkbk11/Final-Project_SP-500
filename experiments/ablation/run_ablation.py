"""Rebuild the project features from the raw JSON and run held-out ablations."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    r2_score,
    roc_auc_score,
    roc_curve,
)


HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parents[1] / 'data'
RAW = DATA_ROOT / 'raw' / 'sp500_daily_1996-11-13_to_2026-11-12_raw.json'
ORIGINAL = [
    'return_1d', 'return_5d', 'return_20d', 'volatility_20d',
    'intraday_return', 'intraday_range',
]
ADDED = {
    '趋势': ['close_vs_sma20', 'sma5_vs_sma20'],
    '隔夜与日内': ['overnight_return', 'close_location'],
    '波动率': ['volatility_5d', 'avg_intraday_range_20d'],
    '成交量': ['volume_change_1d', 'volume_vs_prev20'],
}
FULL = ORIGINAL + [column for group in ADDED.values() for column in group]
PARAMS = {
    'tree_method': 'hist', 'max_depth': 3, 'eta': 0.03, 'min_child_weight': 5,
    'subsample': 0.8, 'colsample_bytree': 0.9, 'lambda': 5.0, 'seed': 42,
    'nthread': 4,
}
CLASS_FORMATS = ('.4f', '.2%', '.2%', '.4f')
RETURN_FORMATS = ('.2f', '.2f', '.4f')


def load_daily():
    chart = json.loads(RAW.read_text(encoding='utf-8'))['chart']['result'][0]
    daily = pd.DataFrame(chart['indicators']['quote'][0])
    dates = pd.to_datetime(chart['timestamp'], unit='s', utc=True)
    daily.index = dates.tz_convert('America/New_York').tz_localize(None).normalize()
    daily = daily.sort_index()
    if daily.index.hasnans or not daily.index.is_unique:
        raise ValueError('Daily bars must have valid, unique dates.')
    prices = ['open', 'high', 'low', 'close']
    daily[prices] = daily[prices].astype(float).round(3)
    if not (np.isfinite(daily[prices]) & daily[prices].gt(0)).all().all():
        raise ValueError('Daily bars contain invalid OHLC prices.')
    return daily


def build_features(daily):
    open_, high, low, close = (daily[column] for column in ('open', 'high', 'low', 'close'))
    volume = daily['volume'].where(daily['volume'].gt(0))
    price_range = high - low
    features = pd.DataFrame(index=daily.index)
    for days in (1, 5, 20):
        features[f'return_{days}d'] = close.pct_change(days, fill_method=None)
    features['volatility_20d'] = features['return_1d'].rolling(20).std()
    features['intraday_return'] = close / open_ - 1
    features['intraday_range'] = price_range / open_
    sma20 = close.rolling(20).mean()
    features['close_vs_sma20'] = close / sma20 - 1
    features['sma5_vs_sma20'] = close.rolling(5).mean() / sma20 - 1
    features['overnight_return'] = open_ / close.shift(1) - 1
    features['close_location'] = (close - low) / price_range.where(price_range.gt(0))
    features['volatility_5d'] = features['return_1d'].rolling(5).std()
    features['avg_intraday_range_20d'] = features['intraday_range'].rolling(20).mean()
    features['volume_change_1d'] = volume.pct_change(fill_method=None)
    features['volume_vs_prev20'] = volume / volume.shift(1).rolling(20).mean() - 1
    return features


def label_samples(daily, features):
    dates = daily.index.to_series()
    # Integer comparison preserves the strict +0.20% threshold on rounded prices.
    open_mills = (daily['open'] * 1000).round().astype('Int64')
    entry, exit_ = open_mills.shift(-1), open_mills.shift(-2)
    samples = features.assign(
        trade_date=dates.shift(-1), settle_date=dates.shift(-2),
        target_return=daily['open'].shift(-2) / daily['open'].shift(-1) - 1,
        target_class=(500 * (exit_ - entry) > entry).astype('Int8'),
    )
    # All feature sets see the same dates. XGBoost handles missing added inputs.
    return samples.dropna(subset=[*ORIGINAL, 'target_return', 'target_class'])


def build_samples(daily, features):
    holdout = round(len(daily) * 0.1)
    split = pd.Series('train', index=daily.index)
    split.iloc[-2 * holdout:-holdout] = 'val'
    split.iloc[-holdout:] = 'test'
    entry_split, exit_split = split.shift(-1), split.shift(-2)
    samples = label_samples(daily, features)
    usable = samples.loc[entry_split.eq(exit_split) & exit_split.notna()]
    return {name: usable.loc[entry_split.loc[usable.index].eq(name)] for name in ('train', 'val', 'test')}


def fit_model(samples, columns, objective, metric, label):
    matrices = {
        split: xgb.DMatrix(rows[columns], label=rows[label], nthread=PARAMS['nthread'])
        for split, rows in samples.items()
    }
    stop = xgb.callback.EarlyStopping(
        rounds=30, metric_name=metric, data_name='val', maximize=metric == 'auc', save_best=True,
    )
    model = xgb.train(
        dict(PARAMS, objective=objective, eval_metric=metric), matrices['train'],
        num_boost_round=400, evals=[(matrices['val'], 'val')], callbacks=[stop], verbose_eval=False,
    )
    return model, matrices


def evaluate_metrics(samples, columns, objective, metric, label):
    model, matrices = fit_model(samples, columns, objective, metric, label)
    actual = samples['test'][label].to_numpy()
    predicted = model.predict(matrices['test'])
    if objective == 'binary:logistic':
        val_probability = model.predict(matrices['val'])
        fpr, tpr, thresholds = roc_curve(samples['val'][label], val_probability)
        # Select the finite cutoff maximizing balanced accuracy on validation.
        cutoff = thresholds[1:][np.argmax((tpr - fpr)[1:])]
        decision = predicted >= cutoff
        return (
            roc_auc_score(actual, predicted),
            accuracy_score(actual, decision),
            balanced_accuracy_score(actual, decision),
            f1_score(actual, decision, zero_division=0),
        )
    error = predicted - actual
    return (
        np.abs(error).mean() * 10_000,
        np.sqrt(np.mean(error ** 2)) * 10_000,
        r2_score(actual, predicted),
    )


def evaluate(samples, columns, objective, metric, label):
    formats = CLASS_FORMATS if objective == 'binary:logistic' else RETURN_FORMATS
    values = evaluate_metrics(samples, columns, objective, metric, label)
    return tuple(format(value, spec) for value, spec in zip(values, formats, strict=True))


def format_table(title, metrics, rows, first_columns=('特征组合', '特征数')):
    headers = (*first_columns, *metrics)
    lines = [f'### {title}', '', '| ' + ' | '.join(headers) + ' |']
    lines.append('|---|' + '---:|' * (len(headers) - 1))
    lines.extend('| ' + ' | '.join(map(str, row)) + ' |' for row in rows)
    return '\n'.join(lines)


def main():
    daily = load_daily()
    features = build_features(daily)
    samples = build_samples(daily, features)
    test = samples['test']
    split_info = ' / '.join(f'{len(rows):,}' for rows in samples.values())
    test_dates = f'{test.trade_date.iloc[0]:%Y-%m-%d} 至 {test.settle_date.iloc[-1]:%Y-%m-%d}'
    cases = [
        ('仅原特征', ORIGINAL),
        ('原特征 + 全部新增特征', FULL),
        *[(f'去掉新增{group}', [column for column in FULL if column not in removed])
          for group, removed in ADDED.items()],
    ]
    classification = []
    regression = []
    for name, columns in cases:
        classification.append((name, len(columns), *evaluate(samples, columns, 'binary:logistic', 'auc', 'target_class')))
        regression.append((name, len(columns), *evaluate(samples, columns, 'reg:squarederror', 'mae', 'target_return')))
    summary = (
        f'XGBoost｜按时间切分，训练 / 验证 / 测试为 {split_info} 条。'
        f'样本外测试交易区间为 {test_dates}，目标为下一交易日开盘至再下一交易日开盘的收益。'
        '分类按验证集 ROC-AUC 选轮次、按平衡准确率选概率阈值，回归按验证集 MAE 选轮次。'
    )
    report = '\n\n'.join((
        summary,
        format_table('分类消融｜收益率 > +0.20%', ('ROC-AUC ↑', '准确率 ↑', '平衡准确率 ↑', 'F1 ↑'), classification),
        format_table('回归消融｜收益率', ('MAE（基点）↓', 'RMSE（基点）↓', 'R² ↑'), regression),
    )) + '\n'
    (HERE / '消融结果.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
