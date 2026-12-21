"""Evaluate the original XGBoost features in successive forward test windows."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from run_ablation import HERE, ORIGINAL, build_features, fit_model, format_table, label_samples, load_daily


FIRST_YEAR = 2007
WINDOW_YEARS = 2
BOOTSTRAP_REPS = 2000
BLOCK_LENGTH = 20


def forward_windows(samples):
    last_year = samples['settle_date'].iloc[-1].year
    for year in range(FIRST_YEAR, last_year + 1, WINDOW_YEARS):
        validation_start = pd.Timestamp(year - WINDOW_YEARS, 1, 1)
        test_start = pd.Timestamp(year, 1, 1)
        test_end = pd.Timestamp(year + WINDOW_YEARS, 1, 1)
        yield f'{year}–{min(year + WINDOW_YEARS - 1, last_year)}', {
            'train': samples.loc[samples['settle_date'] < validation_start],
            'val': samples.loc[(samples['trade_date'] >= validation_start) & (samples['settle_date'] < test_start)],
            'test': samples.loc[(samples['trade_date'] >= test_start) & (samples['settle_date'] < test_end)],
        }


def sample_blocks(size, rng, block_length=BLOCK_LENGTH):
    block_count = (size + block_length - 1) // block_length
    starts = rng.integers(0, size - block_length + 1, size=(BOOTSTRAP_REPS, block_count))
    blocks = starts[:, :, None] + np.arange(block_length)
    return blocks.reshape(BOOTSTRAP_REPS, -1)[:, :size]


def bootstrap_auc(labels, scores, indices):
    labels = labels[indices]
    ranks = rankdata(scores[indices], method='average', axis=1)
    positive = labels.sum(axis=1)
    pairs = positive * (labels.shape[1] - positive)
    numerator = (ranks * labels).sum(axis=1) - positive * (positive + 1) / 2
    return np.divide(numerator, pairs, out=np.full(len(pairs), np.nan), where=pairs > 0)


def interval(replicates, digits):
    lower, upper = np.nanquantile(replicates, [0.025, 0.975])
    return f'[{lower:.{digits}f}, {upper:.{digits}f}]'


def main():
    bars = load_daily()
    samples = label_samples(bars, build_features(bars))
    rng = np.random.default_rng(42)
    rows = []
    aucs, deltas, auc_replicates, delta_replicates = [], [], [], []
    for name, splits in forward_windows(samples):
        classifier, class_matrices = fit_model(splits, ORIGINAL, 'binary:logistic', 'auc', 'target_class')
        regressor, return_matrices = fit_model(splits, ORIGINAL, 'reg:squarederror', 'mae', 'target_return')
        test = splits['test']
        labels = test['target_class'].to_numpy(dtype=int)
        scores = classifier.predict(class_matrices['test'])
        actual = test['target_return'].to_numpy()
        predictions = regressor.predict(return_matrices['test'])
        baseline = splits['train']['target_return'].median()
        model_error = np.abs(actual - predictions) * 10_000
        baseline_error = np.abs(actual - baseline) * 10_000
        error_difference = model_error - baseline_error
        auc = roc_auc_score(labels, scores)
        delta = error_difference.mean()
        indices = sample_blocks(len(test), rng)
        auc_draws = bootstrap_auc(labels, scores, indices)
        delta_draws = error_difference[indices].mean(axis=1)
        aucs.append(auc)
        deltas.append(delta)
        auc_replicates.append(auc_draws)
        delta_replicates.append(delta_draws)
        if test['settle_date'].max().month < 12:
            name += f'（至 {test["settle_date"].max():%m-%d}）'
        rows.append((
            name, f'{len(test):,}', f'{auc:.4f} {interval(auc_draws, 4)}',
            f'{model_error.mean():.2f}', f'{baseline_error.mean():.2f}',
            f'{delta:+.2f} {interval(delta_draws, 2)}',
        ))

    summary = (
        '沿用原 S&P 500 数据、6 项原特征和 XGBoost 设置，预测次日开盘至再下一交易日开盘的收益率。'
        '训练集从 1996 年起逐期扩展，紧接测试期之前的两年用于验证，之后约两年用于测试。'
        '入场和结算都落在同一分区。各测试期互不重叠。'
    )
    comparison = (
        '分类判断收益率是否超过 +0.20%，随机排序的 ROC-AUC 为 0.5000。'
        '回归基准为每期训练集的收益率中位数，ΔMAE 为模型减基准，负值表示模型误差更小。'
        f'方括号为按 {BLOCK_LENGTH} 个连续交易样本分块重采样 {BOOTSTRAP_REPS:,} 次得到的 95% 区间。'
    )
    mean_auc = np.mean(aucs)
    mean_delta = np.mean(deltas)
    auc_mean_ci = interval(np.asarray(auc_replicates).mean(axis=0), 4)
    delta_mean_ci = interval(np.asarray(delta_replicates).mean(axis=0), 2)
    overall = (
        f'{len(rows)} 期等权平均 ROC-AUC 为 {mean_auc:.4f} {auc_mean_ci}，'
        f'ΔMAE 为 {mean_delta:+.2f} {delta_mean_ci} 基点。'
        f'ROC-AUC 高于 0.5000 的有 {sum(auc > 0.5 for auc in aucs)} 期，'
        f'回归 MAE 低于基准的有 {sum(delta < 0 for delta in deltas)} 期。'
        '结果衡量同一指数在历史上的跨期表现，跨市场泛化需要另用数据检验。'
    )
    report = '\n\n'.join((
        summary, comparison,
        format_table('模型稳定性前推检验',
                     ('分类 ROC-AUC ↑', '回归 MAE ↓（基点）', '基准 MAE（基点）', 'ΔMAE ↓（基点）'),
                     rows, ('测试期', '样本数')),
        overall,
    )) + '\n'
    (HERE / '模型稳定性检验.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
