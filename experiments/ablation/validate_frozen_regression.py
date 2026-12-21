"""Fit S&P 500 candidates, then score the saved models on two new data sets."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from check_stability import WINDOW_YEARS, forward_windows, sample_blocks
from compare_regression import (
    BASIS_POINTS, METRICS, TARGET, WINDOWS, constant, differences, fit_linear,
    loss, mean_delta, test_loss, training_window, validation_loss,
)
from run_ablation import DATA_ROOT, HERE, ORIGINAL, RAW, build_features, fit_model, format_table, label_samples, load_daily


OUTPUT = HERE / '冻结复核'
MODELS = OUTPUT / '冻结模型.joblib'
MANIFEST = OUTPUT / '冻结设置.json'
DATA_CUTOFF = pd.Timestamp('2026-11-12')
RECENT_END = pd.Timestamp('2026-11-19')
VIX_FEATURE = 'prev_log_vix'
OHLC = ['open', 'high', 'low', 'close']
ARMS = {'原特征': ORIGINAL, '原特征 + VIX': [*ORIGINAL, VIX_FEATURE]}
FAMILIES = {'mae': ('中位数回归', 'XGBoost'), 'rmse': ('岭回归', 'XGBoost')}


@dataclass(frozen=True)
class Model:
    columns: list
    estimator: object
    scaler: object = None

    def predict(self, samples):
        frame = samples[self.columns]
        if self.scaler is not None:
            return self.estimator.predict(self.scaler.transform(frame)) / BASIS_POINTS
        return self.estimator.predict(xgb.DMatrix(frame, nthread=4))


def load_vix():
    raw = pd.read_csv(DATA_ROOT / 'market' / 'vix_history.csv', usecols=['DATE', 'CLOSE'])
    dates = pd.to_datetime(raw['DATE'], format='%m/%d/%Y')
    close = pd.Series(raw['CLOSE'].to_numpy(dtype=float), index=pd.DatetimeIndex(dates), name='vix')
    if not close.index.is_unique or not (np.isfinite(close) & close.gt(0)).all():
        raise ValueError('Invalid Cboe VIX history.')
    return close.sort_index()


def align_vix(features, close):
    source = close.rename_axis('vix_date').reset_index()
    source['vix_date'] = source['vix_date'].astype(features.index.dtype)
    lookup = pd.merge_asof(
        pd.DataFrame({'signal_date': features.index}), source,
        left_on='signal_date', right_on='vix_date', allow_exact_matches=False,
        direction='backward', tolerance=pd.Timedelta(days=7),
    )
    if (lookup['vix_date'].notna() & lookup['vix_date'].ge(lookup['signal_date'])).any():
        raise ValueError('VIX close must precede the signal date.')
    return features.assign(**{VIX_FEATURE: np.log(lookup['vix'].to_numpy())})


def samples_with_vix(bars, vix):
    features = align_vix(build_features(bars), vix)
    return label_samples(bars, features).dropna(subset=[VIX_FEATURE])


def read_quotes(file, expected_symbol):
    chart = json.loads((OUTPUT / file).read_text(encoding='utf-8'))['chart']['result'][0]
    if chart['meta']['symbol'] != expected_symbol:
        raise ValueError(f'Wrong symbol in {file}.')
    dates = pd.to_datetime(chart['timestamp'], unit='s', utc=True)
    dates = dates.tz_convert('America/New_York').tz_localize(None).normalize()
    frame = pd.DataFrame(chart['indicators']['quote'][0], index=dates).sort_index()
    frame[OHLC] = frame[OHLC].astype(float).round(3)
    prices = frame[OHLC]
    if not frame.index.is_unique or not (np.isfinite(prices) & prices.gt(0)).all().all():
        raise ValueError(f'Invalid OHLC in {file}.')
    return frame


def development_folds(bars, vix):
    return {name: splits for name, splits in forward_windows(samples_with_vix(bars, vix))
            if bars.index[0] <= pd.Timestamp(int(name[:4]) - WINDOW_YEARS - 10, 1, 1)}


def select_window(period, splits, metric):
    candidates = []
    for name in WINDOWS:
        current = training_window(period, splits, name)
        tree, matrices = fit_model(current, ORIGINAL, METRICS[metric], metric, TARGET)
        score = validation_loss(current, tree.predict(matrices['val']), metric)
        candidates.append((score, name, current, tree))
    return min(candidates, key=lambda candidate: candidate[0])


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze_models():
    bars = load_daily().loc[:DATA_CUTOFF]
    vix = load_vix().loc[:DATA_CUTOFF]
    fits, manifest = {}, {}
    for period, splits in development_folds(bars, vix).items():
        for metric, (linear_name, tree_name) in FAMILIES.items():
            _, window, selected, original_tree = select_window(period, splits, metric)
            fits[period, metric] = {'constant': constant(selected, metric), 'models': {}}
            models = fits[period, metric]['models']
            settings = {}
            for arm, columns in ARMS.items():
                _, scaler, linear = fit_linear(selected, metric, columns)
                if arm == '原特征':
                    tree = original_tree
                else:
                    tree, _ = fit_model(selected, columns, METRICS[metric], metric, TARGET)
                models[linear_name, arm] = Model(columns, linear, scaler)
                models[tree_name, arm] = Model(columns, tree)
                settings[arm] = {'linear_alpha': linear.alpha, 'xgboost_rounds': tree.num_boosted_rounds()}
            manifest[f'{period} {metric.upper()}'] = {
                'window': window, 'train_n': len(selected['train']), 'val_n': len(selected['val']),
                'last_train_settlement': str(selected['train']['settle_date'].max().date()),
                'last_validation_settlement': str(selected['val']['settle_date'].max().date()),
                'settings': settings,
            }
        print(f'已完成 {period} 的 S&P 500 拟合', flush=True)

    joblib.dump(fits, MODELS, compress=3)
    record = {
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'protocol_sha256': file_hash(OUTPUT / '实验方案.md'),
        'source_sp500_sha256': file_hash(RAW),
        'source_vix_sha256': file_hash(DATA_ROOT / 'market' / 'vix_history.csv'),
        'models_sha256': file_hash(MODELS),
        'settings': manifest,
    }
    MANIFEST.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
    print('已保存冻结模型与设置。', flush=True)


def external_folds(bars, vix, development):
    russell = read_quotes('russell2000.json', '^RUT').loc[:DATA_CUTOFF]
    rut_folds = dict(forward_windows(samples_with_vix(russell, vix)))
    tests = {name: rut_folds[name]['test'] for name in development}
    for name, test in tests.items():
        comparison = development[name]['test']
        dates = ['trade_date', 'settle_date']
        pd.testing.assert_frame_equal(test[dates], comparison[dates])

    recent = read_quotes('sp500_extension.json', '^GSPC').loc[:RECENT_END]
    common = recent.index.intersection(bars.index)
    if len(common) < 20:
        raise ValueError('S&P 500 extension needs overlapping data to verify continuity.')
    pd.testing.assert_frame_equal(bars.loc[common, OHLC], recent.loc[common, OHLC])
    extended = pd.concat([bars, recent.loc[recent.index > DATA_CUTOFF]], verify_integrity=True)
    newer = samples_with_vix(extended, vix)
    newer = newer.loc[newer['trade_date'] > DATA_CUTOFF]
    return tests, newer, len(common)


def historical_losses(tests, fits):
    rng = np.random.default_rng(42)
    totals = defaultdict(list)
    for period, test in tests.items():
        indices = sample_blocks(len(test), rng)
        for metric in METRICS:
            fit = fits[period, metric]
            totals[metric, 'constant'].append(test_loss({'test': test}, fit['constant'], metric, indices))
            for (family, arm), model in fit['models'].items():
                totals[metric, family, arm].append(test_loss({'test': test}, model.predict(test), metric, indices))
    return totals


def mean_point(items):
    return np.mean([item.point for item in items])


def wins(deltas):
    return f'{sum(row.point < -1e-8 for row in deltas)}/{len(deltas)}'


def table_rows(totals):
    original_rows, vix_rows = [], []
    for metric, families in FAMILIES.items():
        baseline = totals[metric, 'constant']
        for family in families:
            original = totals[metric, family, '原特征']
            augmented = totals[metric, family, '原特征 + VIX']
            delta = differences(original, baseline)
            vix_delta = differences(augmented, original)
            vix_vs_base = differences(augmented, baseline)
            relative = 100 * (mean_point(original) / mean_point(baseline) - 1)
            original_rows.append((metric.upper(), family, f'{mean_point(original):.3f}',
                                  f'{mean_point(baseline):.3f}', wins(delta), mean_delta(delta), f'{relative:+.3f}%'))
            vix_rows.append((metric.upper(), family, f'{mean_point(augmented):.3f}', wins(vix_delta),
                             mean_delta(vix_delta), mean_delta(vix_vs_base)))
    return original_rows, vix_rows


def recent_rows(test, fits, period):
    rows = []
    actual = test[TARGET].to_numpy()
    for metric, families in FAMILIES.items():
        fit = fits[period, metric]
        baseline = loss((fit['constant'] - actual) * BASIS_POINTS, metric)
        for family in families:
            errors = [loss((fit['models'][family, arm].predict(test) - actual) * BASIS_POINTS, metric)
                      for arm in ARMS]
            rows.append((metric.upper(), family, f'{baseline:.3f}', *(f'{value:.3f}' for value in errors)))
    return rows


def score_models():
    recorded = json.loads(MANIFEST.read_text(encoding='utf-8'))
    for key, path in {'models': MODELS, 'protocol': OUTPUT / '实验方案.md',
                      'source_sp500': RAW, 'source_vix': DATA_ROOT / 'market' / 'vix_history.csv'}.items():
        if file_hash(path) != recorded[f'{key}_sha256']:
            raise ValueError(f'The frozen {key} has changed.')
    fits = joblib.load(MODELS)
    bars = load_daily().loc[:DATA_CUTOFF]
    vix = load_vix()
    development = development_folds(bars, vix)
    transfer, recent, overlap = external_folds(bars, vix, development)
    sp, sp_vix = table_rows(historical_losses({name: sp['test'] for name, sp in development.items()}, fits))
    rut, rut_vix = table_rows(historical_losses(transfer, fits))
    last_period = next(reversed(development))
    recent_start, recent_end = recent['trade_date'].min(), recent['settle_date'].max()
    sources = (
        '[Cboe VIX 历史数据](https://www.cboe.com/tradable_products/vix/vix_historical_data) · '
        '[Yahoo Finance Russell 2000 日线](https://finance.yahoo.com/quote/%5ERUT/history/) · '
        '[Yahoo Finance S&P 500 日线](https://finance.yahoo.com/quote/%5EGSPC/history/)'
    )
    report = '\n\n'.join((
        '沿用下一交易日开盘至再下一交易日开盘的收益目标。主模型分别为 L1 正则化中位数回归和岭回归。'
        'VIX 取信号日前最近已公布收盘值的对数。历史结果按 9 个测试期等权平均，误差单位为基点。'
        'Δ 为模型减比较对象，负值为改善。方括号为 2,000 次配对分块重采样的逐项 95% 区间。'
        f'Russell 2000 全部 {sum(map(len, transfer.values())):,} 条测试收益均来自保留的目标指数，'
        '标准化、模型和常数均只用相应的 S&P 500 历史训练数据。两个指数共享历史日期和市场冲击。',
        format_table('1 原特征模型与常数基准',
                     ('模型', '模型误差', '常数误差', '胜出期数', 'Δ 对常数 [95% 区间]', '相对变化'),
                     [('S&P 500 开发', *row) for row in sp] + [('Russell 2000 复核', *row) for row in rut],
                     ('数据', '指标')),
        format_table('2 新增滞后 VIX 的配对对照',
                     ('模型', '加 VIX 误差', '优于原特征期数', 'Δ 对原特征 [95% 区间]', 'Δ 对常数 [95% 区间]'),
                     [('S&P 500 开发', *row) for row in sp_vix] + [('Russell 2000 复核', *row) for row in rut_vix],
                     ('数据', '指标')),
        f'新增 S&P 500 日线与原数据有 {overlap} 个重合交易日，OHLC 一致。'
        f'新标签覆盖交易区间 {recent_start:%Y-%m-%d} 至 {recent_end:%Y-%m-%d}，'
        f'共 {len(recent)} 条，沿用 {last_period} 的冻结模型。下表为描述性误差。',
        format_table('3 S&P 500 新时段描述性复核', ('常数', '原特征', '原特征加 VIX'),
                     recent_rows(recent, fits, last_period), ('指标', '模型')),
        sources,
    )) + '\n'
    (OUTPUT / '冻结复核结果.md').write_text(report, encoding='utf-8')
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'score'))
    if parser.parse_args().stage == 'freeze':
        freeze_models()
    else:
        score_models()
