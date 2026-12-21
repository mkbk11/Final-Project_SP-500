"""Repeat regression ablations on identical, previously selected forward windows."""

from collections import defaultdict
import json

import numpy as np

from check_stability import forward_windows, sample_blocks
from compare_regression import BASIS_POINTS, METRICS, TARGET, constant, differences, fit_linear, mean_delta, test_loss, training_window
from run_ablation import ADDED, FULL, HERE, ORIGINAL, build_features, fit_model, format_table, label_samples, load_daily


FEATURE_SETS = {
    '原 6 特征': ORIGINAL,
    '全量 14 特征': FULL,
    '去成交量 12 特征': [column for column in FULL if column not in ADDED['成交量']],
}
LINEAR = {'mae': 'L1 正则化中位数回归', 'rmse': '岭回归'}


def linear_prediction(splits, metric, columns):
    medians = splits['train'][columns].median()
    filled = {name: frame.assign(**frame[columns].fillna(medians)) for name, frame in splits.items()}
    _, scaler, model = fit_linear(filled, metric, columns)
    return model.predict(scaler.transform(filled['test'][columns])) / BASIS_POINTS


def run():
    settings = json.loads((HERE / '冻结复核' / '冻结设置.json').read_text(encoding='utf-8'))['settings']
    bars = load_daily().loc[:'2026-11-12']
    folds = dict(forward_windows(label_samples(bars, build_features(bars))))
    periods = [period for period in folds if f'{period} MAE' in settings]
    rng = np.random.default_rng(42)
    totals = defaultdict(list)
    for period in periods:
        splits = folds[period]
        indices = sample_blocks(len(splits['test']), rng)
        for metric, objective in METRICS.items():
            previous = settings[f'{period} {metric.upper()}']
            current = training_window(period, splits, previous['window'])
            if (len(current['train']), len(current['val'])) != (previous['train_n'], previous['val_n']):
                raise ValueError(f'Training or validation dates changed for {period} {metric}.')
            totals[metric, '常数'].append(test_loss(current, constant(current, metric), metric, indices))
            for label, columns in FEATURE_SETS.items():
                linear = linear_prediction(current, metric, columns)
                tree, matrices = fit_model(current, columns, objective, metric, TARGET)
                totals[metric, LINEAR[metric], label].append(test_loss(current, linear, metric, indices))
                totals[metric, 'XGBoost', label].append(test_loss(current, tree.predict(matrices['test']), metric, indices))
        print(f'已完成 {period}', flush=True)

    def wins(deltas):
        return f'{sum(value.point < -1e-8 for value in deltas)}/{len(deltas)}'

    rows, volume_rows = [], []
    for metric in METRICS:
        for model in (LINEAR[metric], 'XGBoost'):
            original = totals[metric, model, '原 6 特征']
            full = totals[metric, model, '全量 14 特征']
            without_volume = totals[metric, model, '去成交量 12 特征']
            against_full = differences(without_volume, full)
            volume_rows.append((metric.upper(), model, wins(against_full), mean_delta(against_full)))
            for label in FEATURE_SETS:
                results = totals[metric, model, label]
                versus_original = differences(results, original)
                versus_constant = differences(results, totals[metric, '常数'])
                rows.append((
                    metric.upper(), model, label, f'{np.mean([value.point for value in results]):.3f}',
                    '—' if results is original else wins(versus_original),
                    '—' if results is original else mean_delta(versus_original),
                    wins(versus_constant), mean_delta(versus_constant),
                ))

    test_n = sum(len(folds[period]['test']) for period in periods)
    report = '\n\n'.join((
        f'S&P 500 原数据，2009–2026 年 {len(periods)} 个前推测试期，{test_n:,} 个测试样本。'
        '每期同一指标下全部模型和特征组共用上一轮已选定的训练窗口、验证集和测试集。'
        '线性模型的正则化强度、XGBoost 的轮次均按当期验证集选取。'
        '成交量特征缺失时，线性模型使用当期训练中位数填补，XGBoost 原生处理缺失值。',
        '误差单位为基点，各测试期等权。Δ 为方案误差减比较对象误差，负数表示改善。'
        '方括号为 2,000 次 20 日配对分块重采样的 95% 区间。'
        '常数基准为对应训练集的收益率中位数（MAE）或均值（RMSE）。',
        format_table('滚动窗口特征对照',
                     ('特征组', '误差', '优于原 6 期数', 'Δ 对原 6 [95% 区间]', '优于常数期数', 'Δ 对常数 [95% 区间]'),
                     rows, ('指标', '模型')),
        format_table('去成交量的直接对照', ('去量后改善期数', 'Δ（12 减 14）[95% 区间]'),
                     volume_rows, ('指标', '模型')),
    )) + '\n'
    (HERE / '滚动窗口特征复跑.md').write_text(report, encoding='utf-8')
    print(report, flush=True)


if __name__ == '__main__':
    run()
