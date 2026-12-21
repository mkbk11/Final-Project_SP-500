"""Evaluate predeclared feature sets on the identical chronological samples."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_ablation import CLASS_FORMATS, PARAMS, RETURN_FORMATS, evaluate_metrics, format_table


def main():
    config = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8'))
    rows = pd.read_pickle(HERE / 'samples.pkl')
    tasks = json.loads((HERE / 'inputs.json').read_text(encoding='utf-8'))
    outputs = [json.loads(line) for line in (HERE / 'llm_outputs.jsonl').read_text(encoding='utf-8').splitlines()]
    cache = {item['input_hash']: item for item in outputs}
    assert len(tasks) == len(rows)
    assert all(task['input_hash'] in cache for task in tasks)
    for task, date in zip(tasks, rows.index, strict=True):
        assert task['signal_date'] == str(date.date())
        assert task['input_hash'] == hashlib.sha256((config['system'] + task['prompt']).encode()).hexdigest()
        for column, score in zip(config['llm_features'], cache[task['input_hash']]['scores'], strict=True):
            rows.loc[date, column] = score
    assert np.isfinite(rows[config['history_features'] + config['llm_features']]).all().all()
    samples = {split: rows.loc[rows.split.eq(split)] for split in ('train', 'val', 'test')}
    assert samples['train'].settle_date.max() < samples['val'].index.min()
    assert samples['val'].settle_date.max() < samples['test'].index.min()
    assert samples['val'].index.min() > pd.Timestamp(config['official_release'])
    groups = [
        ('A 原特征', config['original_features']),
        ('B 原特征 + 20日历史', config['history_features']),
        ('C B组 + 大模型指标', config['history_features'] + config['llm_features']),
    ]
    classifications, regressions, raw = [], [], []
    for name, columns in groups:
        classification = evaluate_metrics(samples, columns, 'binary:logistic', 'auc', 'target_class')
        regression = evaluate_metrics(samples, columns, 'reg:squarederror', 'mae', 'target_return')
        classifications.append((name, len(columns), *(format(value, spec) for value, spec in zip(classification, CLASS_FORMATS, strict=True))))
        regressions.append((name, len(columns), *(format(value, spec) for value, spec in zip(regression, RETURN_FORMATS, strict=True))))
        raw.append({'group': name, 'features': columns, 'classification': classification, 'regression': regression})
    notes = (
        '本地 Qwen2.5-VL 3B（Q4_K_M）仅接收截至信号日的匿名数值，独立调用，无联网检索、日期、指数名称或未来标签。'
        '输出趋势强度、波动状态、反转倾向三个整数指标。历史窗口为最近20个交易日收益率，另含当前6项原特征。'
        '训练为2020-01-02起的1276条样本，验证为2025-02-03起的228条，测试为2026-01-02至2026-11-12结算的216条。'
        '验证和测试信号日均晚于基础模型2025-01-28发布日期，剔除标签跨集合边界的样本。'
        'XGBoost 参数沿用原实验，随机种子42，分类按验证AUC选轮次、平衡准确率选阈值，回归按验证MAE选轮次。'
    )
    caveat = (
        '这是历史数据上的探索性实验。该历史测试区间在先前实验中已被查看。'
        '已核对模型文件摘要与公开版本、限制输入并检查时间边界，原始预训练语料无法独立审计，因此不声称已证明绝对零泄露。'
        '基础模型发布日期见[官方发布记录](https://github.com/QwenLM/Qwen2.5-VL)。'
    )
    report = '\n\n'.join([
        notes,
        format_table('分类｜次日开盘至再下一日开盘收益 > +0.20%',
                     ('ROC-AUC ↑', '准确率 ↑', '平衡准确率 ↑', 'F1 ↑'), classifications),
        format_table('回归｜次日开盘至再下一日开盘收益',
                     ('MAE（基点）↓', 'RMSE（基点）↓', 'R² ↑'), regressions),
        caveat,
    ]) + '\n'
    score_counts = {column: rows[column].value_counts().sort_index().to_dict() for column in config['llm_features']}
    (HERE / 'metrics.json').write_text(json.dumps({
        'groups': raw, 'xgboost_params': PARAMS, 'llm_score_counts': score_counts,
        'samples': {name: len(frame) for name, frame in samples.items()},
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    (HERE / '大模型对比结果.md').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
