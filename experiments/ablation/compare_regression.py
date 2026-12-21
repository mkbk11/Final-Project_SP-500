"""Run the four forward-validation comparisons for return regression."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.preprocessing import StandardScaler

from check_stability import WINDOW_YEARS, forward_windows, interval, sample_blocks
from run_ablation import HERE, ORIGINAL, build_features, fit_model, format_table, label_samples, load_daily


METRICS = {'mae': 'reg:absoluteerror', 'rmse': 'reg:squarederror'}
WINDOWS = {'全部历史': None, '最近 5 年': 5, '最近 10 年': 10}
HORIZONS = (1, 5, 10)
LAD_ALPHAS = (0.001, 0.01, 0.05, 0.1)
RIDGE_ALPHAS = (0.1, 10, 100, 1_000, 10_000)
BASIS_POINTS = 10_000
TARGET = 'target_return'


@dataclass(frozen=True)
class Forecast:
    validation_loss: float
    test: np.ndarray


@dataclass(frozen=True)
class Loss:
    point: float
    draws: np.ndarray


def loss(error_in_bp, metric, axis=None):
    if metric == 'mae':
        return np.abs(error_in_bp).mean(axis=axis)
    return np.sqrt(np.mean(np.square(error_in_bp), axis=axis))


def validation_loss(splits, prediction, metric):
    actual = splits['val'][TARGET].to_numpy()
    return loss((prediction - actual) * BASIS_POINTS, metric)


def constant(splits, metric):
    target = splits['train'][TARGET]
    return target.median() if metric == 'mae' else target.mean()


def xgboost_forecast(splits, metric, objective=None):
    model, matrices = fit_model(splits, ORIGINAL, objective or METRICS[metric], metric, TARGET)
    val = model.predict(matrices['val'])
    return Forecast(validation_loss(splits, val, metric), model.predict(matrices['test']))


def fit_linear(splits, metric, columns=ORIGINAL):
    train = splits['train']
    scaler = StandardScaler().fit(train[columns])
    x_train = scaler.transform(train[columns])
    x_val = scaler.transform(splits['val'][columns])
    y_train = train[TARGET].to_numpy() * BASIS_POINTS
    candidates = []
    if metric == 'mae':
        estimators = [QuantileRegressor(quantile=0.5, alpha=alpha, solver='highs') for alpha in LAD_ALPHAS]
    else:
        estimators = [Ridge(alpha=alpha) for alpha in RIDGE_ALPHAS]
    for estimator in estimators:
        estimator.fit(x_train, y_train)
        if metric == 'mae' and not np.any(estimator.coef_):
            # A fitted median can be non-unique. Use the same midpoint as the constant baseline.
            estimator.intercept_ = np.median(y_train)
        score = validation_loss(splits, estimator.predict(x_val) / BASIS_POINTS, metric)
        candidates.append((score, estimator))
    score, selected = min(candidates, key=lambda candidate: candidate[0])
    return score, scaler, selected


def linear_forecast(splits, metric):
    score, scaler, selected = fit_linear(splits, metric)
    x_test = scaler.transform(splits['test'][ORIGINAL])
    return Forecast(score, selected.predict(x_test) / BASIS_POINTS)


def test_loss(splits, forecast, metric, indices):
    actual = splits['test'][TARGET].to_numpy()
    errors = (forecast - actual) * BASIS_POINTS
    return Loss(loss(errors, metric), loss(errors[indices], metric, axis=1))


def differences(results, references):
    return [Loss(result.point - ref.point, result.draws - ref.draws)
            for result, ref in zip(results, references, strict=True)]


def mean_delta(deltas):
    point = np.mean([delta.point for delta in deltas])
    draws = np.mean([delta.draws for delta in deltas], axis=0)
    return f'{point:+.3f} {interval(draws, 3)}'


def summary_cells(metric, results, references):
    deltas = differences(results, references)
    wins = sum(delta.point < -1e-8 for delta in deltas)
    model_loss = np.mean([value.point for value in results])
    constant_loss = np.mean([value.point for value in references])
    return (metric.upper(), f'{model_loss:.3f}', f'{constant_loss:.3f}',
            f'{wins}/{len(results)}', mean_delta(deltas))


def training_window(period, splits, window):
    years = WINDOWS[window]
    if years is None:
        return splits
    val_year = int(period[:4]) - WINDOW_YEARS
    start = pd.Timestamp(val_year - years, 1, 1)
    train = splits['train']
    return dict(splits, train=train.loc[train['trade_date'] >= start])


def compare_objectives(windows, rng):
    totals = defaultdict(list)
    for _, splits in windows:
        indices = sample_blocks(len(splits['test']), rng)
        legacy = xgboost_forecast(splits, 'mae', objective='reg:squarederror')
        for metric in METRICS:
            aligned = xgboost_forecast(splits, metric)
            totals[metric, '基准'].append(test_loss(splits, constant(splits, metric), metric, indices))
            totals[metric, '旧设定'].append(test_loss(splits, legacy.test, metric, indices))
            totals[metric, '对齐'].append(test_loss(splits, aligned.test, metric, indices))

    rows = []
    align_labels = {'mae': '绝对误差 / MAE', 'rmse': '平方误差 / RMSE'}
    for metric in METRICS:
        baseline = totals[metric, '基准']
        legacy = totals[metric, '旧设定']
        aligned = totals[metric, '对齐']
        rows.append(('平方误差 / MAE', *summary_cells(metric, legacy, baseline), '—'))
        rows.append((align_labels[metric], *summary_cells(metric, aligned, baseline),
                     mean_delta(differences(aligned, legacy))))
    return rows


def compare_windows(windows, rng):
    totals = defaultdict(list)
    choices = {metric: {} for metric in METRICS}
    selected_inputs = {}
    for period, splits in windows:
        indices = sample_blocks(len(splits['test']), rng)
        for metric in METRICS:
            candidates = {}
            for window in WINDOWS:
                current = training_window(period, splits, window)
                forecast = xgboost_forecast(current, metric)
                measured = test_loss(current, forecast.test, metric, indices)
                baseline = test_loss(current, constant(current, metric), metric, indices)
                totals[metric, window, '模型'].append(measured)
                totals[metric, window, '基准'].append(baseline)
                candidates[window] = (current, forecast, measured, baseline)
            selected = min(candidates, key=lambda window: candidates[window][1].validation_loss)
            current, forecast, measured, baseline = candidates[selected]
            choices[metric][period] = selected
            selected_inputs[metric, period] = (current, forecast)
            totals[metric, '验证集选窗口', '模型'].append(measured)
            totals[metric, '验证集选窗口', '基准'].append(baseline)

    rows = []
    for metric in METRICS:
        full_history = totals[metric, '全部历史', '模型']
        for window in (*WINDOWS, '验证集选窗口'):
            results = totals[metric, window, '模型']
            references = totals[metric, window, '基准']
            versus_full = '—' if window == '全部历史' else mean_delta(differences(results, full_history))
            rows.append((window, *summary_cells(metric, results, references), versus_full))
    return rows, choices, selected_inputs


def compare_models(windows, selected_inputs, rng):
    totals = defaultdict(list)
    choices = {metric: Counter() for metric in METRICS}
    for period, splits in windows:
        indices = sample_blocks(len(splits['test']), rng)
        for metric in METRICS:
            current, xgb = selected_inputs[metric, period]
            linear = linear_forecast(current, metric)
            candidates = {'正则化线性': linear, 'XGBoost': xgb}
            choices[metric][min(candidates, key=lambda name: candidates[name].validation_loss)] += 1
            totals[metric, '常数预测'].append(test_loss(current, constant(current, metric), metric, indices))
            for name, forecast in candidates.items():
                totals[metric, name].append(test_loss(current, forecast.test, metric, indices))

    rows = []
    for metric in METRICS:
        baseline = totals[metric, '常数预测']
        linear = totals[metric, '正则化线性']
        for name in ('常数预测', '正则化线性', 'XGBoost'):
            results = totals[metric, name]
            versus_linear = mean_delta(differences(results, linear)) if name == 'XGBoost' else '—'
            rows.append((name, *summary_cells(metric, results, baseline), versus_linear))
    return rows, choices


def horizon_samples(bars, features, horizon):
    dates = bars.index.to_series()
    open_ = bars['open']
    # The 10-day settlement bounds every horizon, giving them identical signal dates.
    return features.assign(
        trade_date=dates.shift(-1), settle_date=dates.shift(-(max(HORIZONS) + 1)),
        target_return=open_.shift(-(horizon + 1)) / open_.shift(-1) - 1,
    ).dropna(subset=[*ORIGINAL, 'settle_date', TARGET])


def compare_horizons(bars, features, window_choices):
    rows = []
    for horizon in HORIZONS:
        # Reuse the same block draws on the same test signal dates at every horizon.
        rng = np.random.default_rng(42)
        totals = defaultdict(list)
        families = {metric: Counter() for metric in METRICS}
        for period, splits in forward_windows(horizon_samples(bars, features, horizon)):
            if period not in window_choices['mae']:
                continue
            indices = sample_blocks(len(splits['test']), rng, block_length=40)
            for metric in METRICS:
                current = training_window(period, splits, window_choices[metric][period])
                candidates = {'线性': linear_forecast(current, metric), '树': xgboost_forecast(current, metric)}
                selected = min(candidates, key=lambda name: candidates[name].validation_loss)
                families[metric][selected] += 1
                totals[metric, '模型'].append(test_loss(current, candidates[selected].test, metric, indices))
                totals[metric, '基准'].append(test_loss(current, constant(current, metric), metric, indices))

        for metric in METRICS:
            results, refs = totals[metric, '模型'], totals[metric, '基准']
            relative = [Loss(100 * (result.point / ref.point - 1), 100 * (result.draws / ref.draws - 1))
                        for result, ref in zip(results, refs, strict=True)]
            count = families[metric]
            rows.append((f'{horizon} 日', *summary_cells(metric, results, refs), mean_delta(relative),
                         f'{count["线性"]} / {count["树"]}'))
        print(f'已完成 {horizon} 日预测周期', flush=True)
    return rows


def main():
    bars = load_daily()
    features = build_features(bars)
    forward = list(forward_windows(label_samples(bars, features)))
    common = [(period, splits) for period, splits in forward
              if bars.index[0] <= pd.Timestamp(int(period[:4]) - WINDOW_YEARS - 10, 1, 1)]
    rng = np.random.default_rng(42)
    objectives = compare_objectives(forward, rng)
    print('已完成训练与评价目标对照', flush=True)
    windows, window_choices, selected_inputs = compare_windows(common, rng)
    print('已完成训练窗口对照', flush=True)
    models, model_choices = compare_models(common, selected_inputs, rng)
    print('已完成常数、线性与 XGBoost 对照', flush=True)
    horizons = compare_horizons(bars, features, window_choices)

    core = ('评价指标', '模型误差', '常数误差', '优于基准期数', 'Δ误差 [95% CI]')
    counts = []
    for metric in METRICS:
        windows_count = Counter(window_choices[metric].values())
        windows_text = ' / '.join(str(windows_count[name]) for name in WINDOWS)
        families = model_choices[metric]
        counts.append(f'{metric.upper()} 选全部 / 5 年 / 10 年分别为 {windows_text} 期，'
                      f'线性 / XGBoost 的验证集胜出期数为 {families["正则化线性"]} / {families["XGBoost"]}')
    report = '\n\n'.join((
        '沿用 S&P 500 原数据和 6 项原特征。信号在 t 日收盘，预测从 t+1 开盘到 t+H+1 开盘的收益。'
        '每期验证集为测试开始前的两个日历年。各项误差是测试期等权平均，单位为基点。'
        'MAE 的常数基准是同训练窗口的收益中位数，RMSE 的基准是同窗口的收益均值。'
        '差值均为方案减比较对象，负数表示误差更小。95% CI 用期内配对分块重采样 2,000 次，'
        '第 1–3 项用 20 日块，第 4 项用 40 日块。区间以已拟合模型和这些历史测试期为条件。',
        format_table('1 训练目标与评价指标（2007–2026，10 期）',
                     (*core, '较旧设定变化 [95% CI]'), objectives, ('训练损失 / 验证指标',)),
        '第 2–4 项统一使用 2009–2026 的 9 个测试期，以确保最近 10 年训练窗口完整。'
        '窗口和模型参数均以每期验证误差选择。',
        format_table('2 训练窗口', (*core, '较全部历史变化 [95% CI]'), windows, ('训练窗口',)),
        '。'.join(counts) + '。',
        format_table('3 常数、正则化线性与 XGBoost', (*core, '较线性变化 [95% CI]'), models, ('模型',)),
        '第 3 项各模型共享第 2 项按验证集选出的窗口。线性模型在训练集标准化特征，'
        'MAE 轨道用带 L1 正则的中位数回归，RMSE 轨道用岭回归。',
        format_table('4 预测周期', (*core, '相对常数变化（%）[95% CI]', '验证集选线性 / XGBoost（期）'),
                     horizons, ('周期',)),
        '第 4 项沿用第 2 项选出的窗口，每个周期在验证集重新选择线性模型或 XGBoost。'
        '三个周期使用相同信号日，并按最长 10 日标签在每个分区收尾处统一剔除越界样本。'
        '相对误差变化先在每期除以该期常数误差，再对各期等权平均。',
    )) + '\n'
    (HERE / '回归改进对照.md').write_text(report, encoding='utf-8')
    print(report, flush=True)


if __name__ == '__main__':
    main()
