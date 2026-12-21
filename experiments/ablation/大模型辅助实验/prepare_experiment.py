"""Freeze historical inputs and the protocol before LLM feature extraction."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_ablation import ORIGINAL, build_features, load_daily

MODEL = 'qwen2.5vl:3b'
DIGEST = 'fb90415cde1ef08aa669ae74b082d49b158729b6db1ab183c941417d507e71a1'
SYSTEM = (
    'Analyze only the supplied anonymous numerical history. No dates, asset identity, '
    'external information or future observations are available. Summarize the observed '
    'pattern. Output exactly three integer scores as a JSON array [trend,volatility,reversal]. '
    'Trend: -2 strongly downward, -1 downward, 0 flat, 1 upward, 2 strongly upward. '
    'Volatility: 0 very low, 1 low, 2 medium, 3 high, 4 very high. '
    'Reversal: 0 very weak through 4 very strong evidence the most recent trend is reversing. '
    'Return only the array, without explanations.'
)


def prompt_for(row):
    history = [round(row[f'return_lag_{lag}'] * 10000) for lag in range(19, 0, -1)]
    history.append(round(row['return_1d'] * 10000))
    current = [round(row[column] * 10000) for column in ORIGINAL]
    return (
        f'Last 20 daily returns, oldest to newest, in basis points: {history}. '
        f'Current [return1d,return5d,return20d,volatility20d,intradayReturn,intradayRange] '
        f'in basis points: {current}. Scores:'
    )


def main():
    daily = load_daily()
    features = build_features(daily)[ORIGINAL].copy()
    for lag in range(1, 20):
        features[f'return_lag_{lag}'] = features['return_1d'].shift(lag)
    dates = daily.index.to_series()
    mills = (daily['open'] * 1000).round().astype('Int64')
    entry, exit_ = mills.shift(-1), mills.shift(-2)
    samples = features.assign(
        trade_date=dates.shift(-1), settle_date=dates.shift(-2),
        target_return=daily['open'].shift(-2) / daily['open'].shift(-1) - 1,
        target_class=(500 * (exit_ - entry) > entry).astype('Int8'),
    ).dropna()
    samples.index.name = 'signal_date'
    train = samples.loc[(samples.index >= '2020-01-01') & (samples.settle_date < '2025-02-01')]
    val = samples.loc[(samples.index >= '2025-02-01') & (samples.settle_date < '2026-01-01')]
    test = samples.loc[samples.index >= '2026-01-01']
    assert train.settle_date.max() < val.index.min()
    assert val.settle_date.max() < test.index.min()
    pool = pd.concat([train.assign(split='train'), val.assign(split='val'), test.assign(split='test')])
    pool.to_pickle(HERE / 'samples.pkl')
    tasks = []
    for date, row in pool.iterrows():
        prompt = prompt_for(row)
        tasks.append({
            'signal_date': str(date.date()), 'prompt': prompt,
            'input_hash': hashlib.sha256((SYSTEM + prompt).encode()).hexdigest(),
        })
    (HERE / 'inputs.json').write_text(json.dumps(tasks, ensure_ascii=False), encoding='utf-8')
    config = {
        'model': MODEL, 'model_digest': DIGEST, 'system': SYSTEM,
        'official_release': '2025-01-28',
        'release_source': 'https://github.com/QwenLM/Qwen2.5-VL',
        'original_features': ORIGINAL, 'history_features': list(features.columns),
        'llm_features': ['llm_trend', 'llm_volatility', 'llm_reversal'],
        'options': {'temperature': 0, 'seed': 42, 'num_predict': 32, 'num_ctx': 2048},
        'splits': {name: {
            'samples': len(frame), 'first_signal': str(frame.index.min().date()),
            'last_settlement': str(frame.settle_date.max().date()),
        } for name, frame in [('train', train), ('val', val), ('test', test)]},
        'selection': 'validation AUC and balanced accuracy for classification; validation MAE for regression',
        'caveats': [
            'Local quantized checkpoint identity is pinned by digest; original pretraining corpus cannot be audited.',
            'Historical test observations were already explored in previous experiments.',
            'LLM scores are retrospective features; validation and test signal dates follow the base model release.',
        ],
    }
    (HERE / 'protocol.json').write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')
    # Confirm the extractor input contains neither target nor identity metadata.
    for date in [train.index[0], val.index[0], test.index[-1]]:
        truncated = build_features(daily.loc[:date])[ORIGINAL]
        np.testing.assert_allclose(truncated.loc[date], features.loc[date, ORIGINAL], rtol=0, atol=0)
    print(json.dumps(config['splits'], ensure_ascii=False))


if __name__ == '__main__':
    main()
