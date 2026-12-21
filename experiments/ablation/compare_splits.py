"""Compare chronological and random partitions of the same eligible signal dates."""

import numpy as np
import pandas as pd

from run_ablation import (
    CLASS_FORMATS,
    HERE,
    ORIGINAL,
    RETURN_FORMATS,
    build_features,
    build_samples,
    evaluate_metrics,
    format_table,
    load_daily,
)


SEEDS = range(42, 72)


def random_split(pool, counts, seed):
    order = np.random.default_rng(seed).permutation(len(pool))
    positions = np.split(order, np.cumsum(list(counts.values())[:-1]))
    return {
        name: pool.iloc[np.sort(indices)]
        for name, indices in zip(counts, positions, strict=True)
    }


def comparison_rows(chronological, random_partitions, objective, metric, label, formats):
    timed = evaluate_metrics(chronological, ORIGINAL, objective, metric, label)
    randomized = np.asarray([
        evaluate_metrics(samples, ORIGINAL, objective, metric, label)
        for samples in random_partitions
    ])
    average = randomized.mean(axis=0)
    spread = randomized.std(axis=0, ddof=1)
    return [
        ('时序划分', *(format(value, spec) for value, spec in zip(timed, formats, strict=True))),
        ('随机划分', *(f'{mean:{spec}} ± {std:{spec}}' for mean, std, spec in
                     zip(average, spread, formats, strict=True))),
    ]


def main():
    daily = load_daily()
    chronological = build_samples(daily, build_features(daily))
    counts = {name: len(samples) for name, samples in chronological.items()}
    pool = pd.concat(chronological.values(), verify_integrity=True)
    random_partitions = [random_split(pool, counts, seed) for seed in SEEDS]
    classification = comparison_rows(
        chronological, random_partitions, 'binary:logistic', 'auc', 'target_class', CLASS_FORMATS,
    )
    regression = comparison_rows(
        chronological, random_partitions, 'reg:squarederror', 'mae', 'target_return', RETURN_FORMATS,
    )
    split_sizes = ' / '.join(f'{size:,}' for size in counts.values())
    test = chronological['test']
    test_dates = f'{test.trade_date.iloc[0]:%Y-%m-%d} 至 {test.settle_date.iloc[-1]:%Y-%m-%d}'
    summary = (
        f'XGBoost 使用相同的 6 项原特征、超参数和样本池。两种划分的训练集 / 验证集 / 测试集均为 {split_sizes} 条。'
        f'随机划分按样本行打乱，重复 {len(SEEDS)} 次（随机种子 {SEEDS.start}–{SEEDS.stop - 1}），表中为均值 ± 样本标准差。'
        '分类按验证集 ROC-AUC 选轮次、按平衡准确率选概率阈值，回归按验证集 MAE 选轮次。'
    )
    note = (
        f'时序测试集的交易区间为 {test_dates}。随机划分的测试样本散布在整个历史区间，'
        '训练集可以包含晚于测试样本的行情。评估向未来预测的表现时，应看时序划分结果。'
    )
    report = '\n\n'.join((
        summary,
        format_table('分类｜次日开盘至再下一交易日开盘的收益率是否超过 +0.20%',
                     ('ROC-AUC ↑', '准确率 ↑', '平衡准确率 ↑', 'F1 ↑'), classification, ('划分方式',)),
        format_table('回归｜次日开盘至再下一交易日开盘的收益率',
                     ('MAE（基点）↓', 'RMSE（基点）↓', 'R² ↑'), regression, ('划分方式',)),
        note,
    )) + '\n'
    (HERE / '划分方法对比.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
