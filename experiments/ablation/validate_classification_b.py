"""Freeze A/B/D classifiers on S&P 500, then score them on Nasdaq Composite."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score, roc_curve

from check_stability import bootstrap_auc, forward_windows, interval, sample_blocks
from classify_macro_market import DATA, EASTERN, FIRST_INPUT, FIRST_TEST_YEAR, GROUPS, LAST_INPUT, MARKET, macro_features, market_features
from run_ablation import ORIGINAL, build_features, fit_model, format_table, label_samples, load_daily


OUTPUT = DATA / 'B组冻结复核'
PROTOCOL = OUTPUT / '实验方案.md'
MODELS = OUTPUT / '冻结分类模型.joblib'
MANIFEST = OUTPUT / '冻结分类设置.json'
ARM_NAMES = {group[0]: group for group in GROUPS if group[0] in 'ABD'}
ARMS = {arm: GROUPS[name] for arm, name in ARM_NAMES.items()}
LABEL = 'target_class'


def input_folds(bars, shared):
    base = build_features(bars).loc[FIRST_INPUT:, ORIGINAL]
    samples = label_samples(bars, base.join(shared)).dropna(subset=MARKET)
    return {period: samples for period, samples in forward_windows(samples)
            if int(period[:4]) >= FIRST_TEST_YEAR}


def sp500_inputs():
    bars = load_daily().loc[:LAST_INPUT]
    dates = bars.loc[FIRST_INPUT:].index
    market = market_features(dates)
    macro, _ = macro_features(dates)
    shared = market.join(macro)
    return input_folds(bars, shared), shared


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze():
    folds, _ = sp500_inputs()
    models, summary = {}, {}
    for period, splits in folds.items():
        for arm, columns in ARMS.items():
            model, matrices = fit_model(splits, columns, 'binary:logistic', 'auc', LABEL)
            fpr, tpr, thresholds = roc_curve(splits['val'][LABEL].to_numpy(dtype=int), model.predict(matrices['val']))
            cutoff = float(thresholds[1:][np.argmax((tpr - fpr)[1:])])
            models[period, arm] = (bytes(model.save_raw(raw_format='ubj')), cutoff)
            summary[f'{period} {arm}'] = {
                'rounds': model.num_boosted_rounds(), 'threshold': cutoff, 'features': columns,
                'last_validation_settlement': str(splits['val']['settle_date'].max().date()),
                'train_n': len(splits['train']), 'validation_n': len(splits['val']),
            }
    joblib.dump(models, MODELS, compress=3)
    MANIFEST.write_text(json.dumps({
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(), 'models_sha256': file_hash(MODELS),
        'protocol_sha256': file_hash(PROTOCOL), 'settings': summary,
    }, ensure_ascii=False, indent=2), encoding='utf-8')


def nasdaq_bars():
    chart = json.loads((OUTPUT / 'nasdaq_composite.json').read_text(encoding='utf-8'))['chart']['result'][0]
    if chart['meta']['symbol'] != '^IXIC':
        raise ValueError('The external data file does not contain the Nasdaq Composite.')
    dates = pd.to_datetime(chart['timestamp'], unit='s', utc=True)
    dates = dates.tz_convert(EASTERN).tz_localize(None).normalize()
    bars = pd.DataFrame(chart['indicators']['quote'][0], index=dates).sort_index().loc[:LAST_INPUT]
    price = bars[['open', 'high', 'low', 'close']]
    if not dates.is_unique or not (np.isfinite(price) & price.gt(0)).all().all():
        raise ValueError('Invalid day or price in the external Nasdaq Composite data.')
    bars[price.columns] = price.astype(float).round(3)
    return bars


def bootstrap_ap(labels, scores, indices):
    """Compute finite-sample AP at each distinct score, including tied predictions."""
    sampled_scores = scores[indices]
    order = np.argsort(-sampled_scores, axis=1, kind='stable')
    ranked_scores = np.take_along_axis(sampled_scores, order, axis=1)
    ranked_labels = np.take_along_axis(labels[indices], order, axis=1)
    ranks = np.arange(indices.shape[1])
    ends = np.column_stack((ranked_scores[:, 1:] != ranked_scores[:, :-1], np.ones(len(indices), dtype=bool)))
    group_end = np.minimum.accumulate(np.where(ends, ranks, ranks[-1])[:, ::-1], axis=1)[:, ::-1]
    tp = np.cumsum(ranked_labels, axis=1)
    precision = np.take_along_axis(tp / (ranks + 1), group_end, axis=1)
    positive = tp[:, -1]
    return np.divide((precision * ranked_labels).sum(axis=1), positive,
                     out=np.full(len(positive), np.nan), where=positive > 0)


def score_folds(folds, models):
    totals = defaultdict(list)
    periods = []
    rng = np.random.default_rng(42)
    for period, splits in folds.items():
        test = splits['test']
        labels = test[LABEL].to_numpy(dtype=int)
        periods.append((period, len(test), int(labels.sum())))
        blocks = sample_blocks(len(test), rng)
        for arm, columns in ARMS.items():
            stored, threshold = models[period, arm]
            model = xgb.Booster(params={'nthread': 4})
            model.load_model(bytearray(stored))
            scores = model.predict(xgb.DMatrix(test[columns], nthread=4))
            predicted = scores >= threshold
            point = (roc_auc_score(labels, scores), average_precision_score(labels, scores),
                     balanced_accuracy_score(labels, predicted), f1_score(labels, predicted, zero_division=0))
            draws = np.stack([bootstrap_auc(labels, scores, blocks), bootstrap_ap(labels, scores, blocks)])
            totals[arm].append((point, draws))
    return totals, periods


def contrasts(totals, candidate, control, metric):
    points, draws = zip(*totals[candidate], strict=True)
    base_points, base_draws = zip(*totals[control], strict=True)
    delta = (np.asarray(points) - np.asarray(base_points))[:, metric]
    difference = np.asarray(draws)[:, metric] - np.asarray(base_draws)[:, metric]
    return f'{delta.mean():+.4f} {interval(np.nanmean(difference, axis=0), 4)}', f'{sum(delta > 1e-12)}/{len(delta)}'


def metric_rows(totals):
    rows = []
    for arm, columns in ARMS.items():
        auc, ap, balanced, f1 = np.mean([point for point, _ in totals[arm]], axis=0)
        rows.append((ARM_NAMES[arm], len(columns), f'{auc:.4f}', f'{ap:.4f}', f'{balanced:.2%}', f'{f1:.4f}'))
    return rows


def score():
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if file_hash(MODELS) != manifest['models_sha256'] or file_hash(PROTOCOL) != manifest['protocol_sha256']:
        raise ValueError('The frozen protocol or classification models have changed.')
    models = joblib.load(MODELS)
    original, shared = sp500_inputs()
    external = input_folds(nasdaq_bars(), shared)
    if list(original) != list(external):
        raise ValueError('The two indices do not cover the same forward periods.')
    for period, folds in external.items():
        dates = ['trade_date', 'settle_date']
        pd.testing.assert_frame_equal(folds['test'][dates], original[period]['test'][dates])

    develop, sp_periods = score_folds(original, models)
    transfer, periods = score_folds(external, models)
    comparison_rows = []
    for a, b in (('B', 'A'), ('D', 'B')):
        auc, auc_wins = contrasts(transfer, a, b, 0)
        ap, ap_wins = contrasts(transfer, a, b, 1)
        comparison_rows.append((f'{a} − {b}', auc, auc_wins, ap, ap_wins))

    n, positive = (sum(row[col] for row in periods) for col in (1, 2))
    report = '\n\n'.join((
        f'冻结 A、B、D 的分类设置，用未经拟合和选参的纳斯达克综合指数做复核。'
        f'6 个前推测试期共 {n:,} 条，正类 {positive:,} 条（{positive/n:.2%}）。'
        '模型、最佳轮次和判断阈值均由 S&P 500 确定。两个指数的测试日期相同。'
        '标签是在 t 日收盘预测 t+1 开盘至 t+2 开盘收益是否严格超过 +0.20%。',
        format_table('纳斯达克综合指数跨指数复核', ('ROC-AUC', 'AP', '平衡准确率', 'F1'),
                     metric_rows(transfer), ('组别', '特征数')),
        format_table('跨指数配对差值', ('ΔAUC [95% 区间]', 'AUC 改善期数', 'ΔAP [95% 区间]', 'AP 改善期数'),
                     comparison_rows, ('比较',)),
        format_table('S&P 500 开发样本复现', ('ROC-AUC', 'AP', '平衡准确率', 'F1'),
                     metric_rows(develop), ('组别', '特征数')),
        format_table('逐期样本数与正类数', ('测试样本', '标普正类', '纳指正类'),
                     [(period, count, source_row[2], positives)
                      for source_row, (period, count, positives) in zip(sp_periods, periods, strict=True)], ('测试期',)),
        '各期等权平均。区间为相同测试日期上的配对分块重采样，每块 20 个样本，共 2,000 次。'
        '该实验衡量跨指数迁移，两个指数处于相同的美国市场时段。'
        '[纳斯达克综合指数官方说明](https://www.nasdaq.com/products/global-indexes/nasdaq-composite) · '
        '[Yahoo Finance 纳斯达克综合指数日线](https://finance.yahoo.com/quote/%5EIXIC/history/)',
    )) + '\n'
    (OUTPUT / 'B组跨指数复核结果.md').write_text(report, encoding='utf-8')
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'score'))
    if parser.parse_args().stage == 'freeze':
        freeze()
        print('已冻结 6 期的 A、B、D 模型和阈值。', flush=True)
    else:
        score()
