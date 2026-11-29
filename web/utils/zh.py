"""Chinese display adapter. Source data, widget values and metric keys stay intact."""
from __future__ import annotations

from functools import wraps
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as _st


TEXT = {
    "Trading Simulator": "交易模拟", "Trustworthy AI Lab": "可信 AI 实验室", "Research Results": "研究结果",
    "Data Preprocessing": "数据预处理", "Feature Engineering": "特征工程",
    "Exploratory Data Analysis": "探索性数据分析", "Classification": "分类预测",
    "Regression": "回归预测", "Model Comparison": "模型对比",
    "Validation Experiments": "验证实验", "Trading Evaluation": "交易评估",
    "Market Regime Analysis": "市场状态分析", "Quantitative Trading": "量化交易",
    "Trustworthy Financial AI": "可信金融 AI", "Research question": "研究问题",
    "Original price": "原始价格特征", "Additional EDA": "扩展分析特征", "Cross-market": "跨市场特征",
    "Train": "训练集", "Validation": "验证集", "Test": "测试集", "Removed boundary": "删除的边界样本",
    "Chronological": "按时间划分", "Random assignment": "随机划分", "Random": "随机划分",
    "Bear": "熊市", "Sideways": "震荡市", "Bull": "牛市",
    "Buy & Hold": "买入并持有", "Buy hold": "买入并持有", "DDQN vote": "DDQN 投票策略",
    "Class A": "分类 A 组", "Class B": "分类 B 组", "Arm A": "A 组", "Arm B": "B 组",
    "Compare A and B": "比较 A、B 两组", "Regression XGB": "回归 XGBoost",
    "Ready": "可用", "Original per-date artifact required": "需要原始逐日预测文件",
    "Buy": "买入", "Sell": "卖出", "Signal": "信号", "End of window": "区间结束", "Missing interval": "缺失区间",
    "N/A": "不适用", "Download CSV": "下载 CSV",
    "common_dates_posthoc": "共同日期 · 事后分析",
    "original_test": "原始测试区间",
    "Field": "字段", "Meaning": "含义", "Split": "数据集", "Rows": "行数",
    "First date": "起始日期", "Last date": "结束日期", "Feature": "特征", "Family": "类别",
    "Definition": "定义", "Unit": "单位", "Task": "任务", "Samples": "样本数",
    "First signal": "首个信号日", "Last signal": "最后信号日", "Count": "数量",
    "Class": "类别", "Model": "模型", "Strategy": "策略", "Input": "输入",
    "Status": "状态", "Experiment": "实验", "Threshold": "阈值", "Lag": "滞后期",
    "Comparison": "对比项目", "Held constant": "保持一致", "Changes": "变化因素",
    "Return": "收益率", "Ratio": "比率", "Percent": "百分比", "Index points": "指数点数",
    "USD": "美元", "bps": "基点", "year": "年份", "state": "市场状态",
    "model": "模型", "strategy": "策略", "note": "说明", "plan_name": "实验方案",
    "feature_mode": "特征模式", "n_test": "测试样本数", "n": "样本数",
    "roc_auc": "ROC-AUC", "ap": "平均精确率", "accuracy": "准确率",
    "balanced_accuracy": "平衡准确率", "f1": "F1 分数", "threshold": "决策阈值",
    "positive_rate": "正类比例", "mae_bp": "MAE（基点）", "rmse_bp": "RMSE（基点）",
    "r2": "R²", "direction_accuracy": "方向准确率", "total_return": "总收益率",
    "max_drawdown": "最大回撤", "sharpe": "夏普比率", "trades": "交易次数",
    "holding_time_fraction": "持仓时间占比", "cost_bps": "单边费用（基点）",
    "sample_count": "样本数", "positive_ratio": "正类比例", "mean_return": "平均收益率",
    "return_std": "收益率标准差", "mean": "均值", "timeline_n": "时间线样本数",
    "class_0": "负类数", "class_1": "正类数", "Initial Capital": "初始资金",
    "Final Portfolio Value": "最终资产", "Total Return": "总收益率",
    "Annualized Return": "年化收益率", "Sharpe Ratio": "夏普比率",
    "Maximum Drawdown": "最大回撤", "Win Rate": "胜率",
    "Number of Trades": "交易次数", "Completed Round Trips": "完成的往返交易",
    "Transaction Costs": "交易费用", "Exposure": "持仓比例", "Sessions": "交易日数",
    "signal_date": "信号日", "trade_date": "入场日", "settle_date": "结算日",
    "execution_date": "执行日", "action": "操作", "index_open": "指数开盘点位",
    "fee": "费用", "portfolio_after_fee": "扣费后资产", "net_pnl": "净盈亏",
    "entry_signal": "入场信号", "reason": "原因", "target_return": "目标收益率",
    "target_class": "目标类别", "portfolio_value": "资产价值", "net_return": "净收益率",
    "transaction_cost": "交易费用", "position": "仓位", "equity": "净值", "drawdown": "回撤",
    "close": "收盘价", "open": "开盘价", "volume": "成交量",
    "Initial capital (USD)": "初始资金（美元）", "First entry on / after": "最早入场日期",
    "Final settlement on / before": "最晚结算日期", "Single-side fee (bps)": "单边交易费用（基点）",
    "Run Backtest": "运行回测", "Strategies to compare": "选择对比策略",
    "Inspect strategy": "查看策略", "Chart measure": "图表指标",
    "Portfolio value": "资产价值", "Cumulative return": "累计收益率",
    "Trade ledger": "交易记录", "Daily portfolio": "每日资产", "Method & data availability": "方法与数据说明",
    "Interactive backtest": "交互式回测", "Saved strategy results": "已保存的策略结果",
    "Test cohort": "测试样本组", "Saved single-side cost (bps)": "已保存的单边费用（基点）",
    "Saved strategies": "已保存的策略", "Transaction cost sensitivity": "交易费用敏感性",
    "Assignment rule": "数据划分方式", "Saved random split seed": "已保存的随机种子",
    "Inspect a test prediction date": "选择测试预测日期", "Partition boundary": "数据集边界",
    "Saved evidence": "已保存的实验依据", "Prediction task": "预测任务",
    "Feature set": "特征组合", "Evaluation metric": "评估指标",
    "Probability threshold · awaiting original predictions": "概率阈值（等待原始预测文件）",
    "Classification model": "分类模型", "Reset to validation-selected threshold": "重置为验证集选定阈值",
    "Decision threshold": "决策阈值", "Evaluation window": "评估区间",
    "Market state": "市场状态", "Strategies": "策略", "Research chapter": "研究章节",
    "Feature family": "特征类别", "Explore a feature": "查看特征",
    "Historical display years": "历史展示年份", "Explore": "查看内容",
    "Target": "预测目标", "Annual summary": "年度统计指标",
    "Classification metric": "分类指标", "Regression metric": "回归指标",
    "Error measure": "误差指标", "Random-split results": "随机划分结果",
    "Result cohort": "结果样本组", "Research map & reproducibility notes": "研究目录与复现说明",
    "Data Leakage": "数据泄露", "Feature Ablation": "特征消融",
    "Model Threshold": "模型阈值", "Market Regimes": "市场状态",
    "Source fields": "原始数据字段", "Initial raw-data partition": "原始数据划分",
    "Original distribution and correlation figures": "原始分布与相关性图",
    "Effective model partitions": "模型实际使用的数据划分",
    "Class balance by EDA partition": "EDA 各数据集的类别分布",
    "Feature correlations": "特征间相关性", "Target correlations": "特征与目标的相关性",
    "Yearly behavior": "逐年统计", "Return tails & dependence": "收益率尾部与相关性",
    "Saved seed variability and original figure": "随机种子结果与原始图",
    "Literature comparison boundaries": "与文献比较的限制",
    "Why does another table show XGBoost RMSE = 91.9011?": "为何另一张表中 XGBoost 的 RMSE 为 91.9011？",
    "State definitions and historical timeline": "市场状态定义与历史时间线",
    "Saved experiment table and timing audit": "已保存实验表及时间核查",
    "Inspect boundary-crossing labels": "检查跨边界标签",
    "Which features were actually tested?": "实际测试了哪些特征？",
    "DDQN seeds and original multi-window chart": "DDQN 随机种子及原始多区间图",
    "Training returns": "训练集收益率", "Excess kurtosis": "超额峰度",
    "Beyond ±3 SD": "超过 ±3 个标准差", "Sample membership": "样本归属",
    "Execution signals": "交易执行信号", "Strategy comparison": "策略对比",
    "Drawdown": "回撤", "State persistence": "状态持续性",
    "State duration": "状态时长", "Trading attribution": "交易收益归因",
    "Saved net return": "已保存的净收益率", "Net return": "净收益率",
    "Net cumulative return": "净累计收益率", "Portfolio value (USD)": "资产价值（美元）",
    "S&P 500 index points": "标普 500 指数点数",
    "S&P 500 closing index points": "标普 500 收盘点位",
    "Closing index points": "收盘指数点位", "Open index": "指数开盘点位",
    "Autocorrelation": "自相关", "Lag (sessions)": "滞后交易日数",
    "ROC-AUC ↑": "ROC-AUC（越高越好）", "RMSE (bps) ↓": "RMSE（基点，越低越好）",
    "Split seed": "划分随机种子", "Random split": "随机划分",
    "Chronological baseline": "时间划分基线", "Metric": "指标",
    "Precision": "精确率", "Recall": "召回率", "Balanced accuracy": "平衡准确率",
    "Accuracy": "准确率", "Average precision": "平均精确率",
    "Positive signals": "正类信号数", "Actual 0": "真实负类", "Actual 1": "真实正类",
    "Predicted 0": "预测负类", "Predicted 1": "预测正类",
    "Signal date": "信号日", "Entry · settlement": "入场与结算日",
    "Unavailable training labels": "尚不可用的训练标签",
    "Total return": "总收益率", "Annualized return": "年化收益率",
    "Maximum drawdown": "最大回撤", "Final portfolio": "最终资产",
    "Test samples": "测试样本数", "Best observed AUC": "最高 AUC",
    "Positive class": "正类比例", "Majority reference": "多数类基线",
    "MLP RMSE": "MLP 的 RMSE", "MLP R2": "MLP 的 R²",
    "Median baseline MAE": "中位数基线 MAE",
    "Shared test samples": "共同测试样本", "DDQN drawdown": "DDQN 回撤",
    "DDQN executions": "DDQN 执行次数",
    "Regression & DDQN · 752 sessions": "回归与 DDQN · 752 个交易日",
    "Classification · 449 sessions": "分类 · 449 个交易日",
    "752-session regression / DDQN": "回归与 DDQN（752 日）",
    "449-session classification": "分类（449 日）",
    "Original test windows": "原始测试区间",
    "Common dates · post-hoc (449)": "共同日期 · 事后分析（449）",
    "Intentional future-feature leakage": "有意加入未来特征",
    "Random vs. chronological split": "随机划分与时间划分",
    "Historical features": "历史特征", "+ Future intraday return": "+ 未来日内收益率",
    "Future feature added": "加入未来特征", "Historical": "历史特征",
    "ROC-AUC": "ROC-AUC", "F1-score": "F1 分数",
    "ROC-AUC ↑": "ROC-AUC（越高越好）", "Average precision ↑": "平均精确率（越高越好）",
    "RMSE (bps) ↓": "RMSE（基点，越低越好）", "MAE (bps) ↓": "MAE（基点，越低越好）",
    "R² ↑": "R²（越高越好）", "F1-score ↑": "F1 分数（越高越好）",
    "Accuracy ↑": "准确率（越高越好）", "Balanced accuracy ↑": "平衡准确率（越高越好）",
    "Direction accuracy": "方向准确率", "Net total return": "净总收益率",
    "Mean duration (sessions)": "平均持续交易日数",
    "Difference: B − A": "差值：B 组 − A 组",
    "Positive class fraction": "正类比例", "Return standard deviation": "收益率标准差",
    "Mean return": "平均收益率",
    "Close / close[-1] − 1": "收盘价 / 前 1 日收盘价 − 1",
    "Close / close[-5] − 1": "收盘价 / 前 5 日收盘价 − 1",
    "Close / close[-20] − 1": "收盘价 / 前 20 日收盘价 − 1",
    "20-session sample SD of daily returns": "过去 20 日收益率的样本标准差",
    "Close / open − 1": "收盘价 / 开盘价 − 1",
    "(High − low) / open": "（最高价 − 最低价）/ 开盘价",
    "Close / SMA20 − 1": "收盘价 / 20 日均价 − 1",
    "SMA5 / SMA20 − 1": "5 日均价 / 20 日均价 − 1",
    "Open / previous close − 1": "开盘价 / 前一日收盘价 − 1",
    "(Close − low) / (high − low)": "（收盘价 − 最低价）/（最高价 − 最低价）",
    "5-session sample SD of daily returns": "过去 5 日收益率的样本标准差",
    "20-session mean intraday range": "过去 20 日日内振幅的均值",
    "Volume / previous volume − 1": "成交量 / 前一日成交量 − 1",
    "Volume / mean(previous 20 volumes) − 1": "成交量 / 前 20 日平均成交量 − 1",
    "Delayed VIX close": "延迟对齐的 VIX 收盘值",
    "Delayed VIX first difference": "延迟对齐的 VIX 一阶差分",
    "Delayed 2-year yield difference × 100": "延迟对齐的 2 年期国债收益率变化 × 100",
    "Delayed DXY percentage change": "延迟对齐的美元指数变化百分比",
    "Delayed CL=F close difference": "延迟对齐的原油期货收盘价差",
    "Unix market timestamp": "Unix 市场时间戳", "Reported market volume": "市场成交量",
    "New York session date": "纽约交易日", "Index points": "指数点数",
    "Historical features": "历史特征", "Future feature added": "加入未来特征",
    "clean": "正常特征", "leak": "未来信息泄露",
}

LONG = {
    "Historical decisions. Measurable outcomes.": "回看历史决策，量化交易结果。",
    "Explore execution timing, portfolio growth, and the cost of trading on the project's held-out market history.": "查看测试集上的交易时点、资产增长与交易成本。",
    "Interrogate the experiment.": "检验实验设计，理解结果。",
    "See how timing, features, decision thresholds, and market conditions change the interpretation of a model's results.": "从时间划分、特征、决策阈值和市场状态四个角度理解模型结果。",
    "From market data to evidence.": "从市场数据到实验依据。",
    "Nine connected studies of short-horizon S&P 500 prediction, evaluation design, and historical trading.": "通过九个章节展示标普 500 短期预测、评估设计与历史交易。",
    "Is the historical market series complete and suitable for chronological analysis?": "历史行情是否完整，能否用于按时间顺序分析？",
    "How can a close-of-day observation predict the next open-to-open return without using future features?": "如何只用当日收盘时已知的信息预测下一段开盘到开盘收益？",
    "How balanced are the labels, how redundant are the features, and what distributional structure appears in returns?": "标签是否均衡、特征是否重复、收益率呈现什么分布特征？",
    "Do five additional cross-market features improve classification on the same historical test samples?": "在相同测试样本上，增加五个跨市场特征能否改善分类？",
    "Can historical price features improve next-open return prediction relative to simple constant forecasts?": "与简单常数预测相比，历史价格特征能否改善下一段收益率预测？",
    "Which changes help under the evaluation metric and sample cohort actually used?": "在相同指标和样本范围下，哪些改变确实有帮助？",
    "How do unavailable future features and non-chronological evaluation change measured performance?": "未来信息和随机划分会怎样改变测得的性能？",
    "How do forecast scores translate into long/cash decisions after transaction costs?": "预测分数在考虑交易费用后如何转化为持有或空仓决策？",
    "Are forecast and trading outcomes similar across historical market states?": "不同历史市场状态下的预测与交易结果是否相近？",
    "The common window has missing intervals. Select a contiguous window; missing predictions are never filled.": "共同测试区间缺少连续交易日。请选择连续区间；不会补造缺失预测。",
    "Saved DDQN replay requires its full 752-session original window. Remove DDQN to compare shorter windows.": "DDQN 重放需要完整的原始 752 日区间。如需比较较短区间，请移除 DDQN。",
    "Full-sample closing index · this is not the open-to-open trading equity curve": "完整样本的收盘指数走势，与开盘到开盘策略净值不同",
    "**Method.** Convert timestamps to New York trading dates, verify uniqueness and market sessions, retain three-decimal OHLC precision, and treat the zero volume observation on 2023-05-24 as missing. Price observations are retained.": "**方法：**将时间戳转换为纽约交易日期，核查日期唯一性和交易日，保留三位小数价格精度，并将 2023-05-24 的零成交量记为缺失。价格记录仍保留。",
    "These raw partitions differ from the effective EDA and model samples after rolling windows and boundary handling.": "原始数据划分与滚动窗口计算、边界处理后的实际分析和建模样本不同。",
    "**Method.** Build backward-looking price features; align external series to their assumed availability dates; remove samples with unavailable model features or incomplete labels. The positive class means a return strictly greater than +0.20%, not simply an upward move.": "**方法：**构造只回看历史的价格特征，按假定可获取日期对齐外部数据，删除特征缺失或标签不完整的样本。正类要求收益率严格大于 +0.20%。",
    "Display filtering happens after computing the historical windows. Cross-market data use the original dxy.json and wti.json inputs, not the newer candidate replacement series.": "先计算历史窗口，再按年份筛选展示范围。跨市场数据使用原始 dxy.json 和 wti.json。",
    "Three feature sets, three distinct purposes": "三组特征分别用于不同分析",
    "EDA examines 14 price/volume features. Classification compares 6 price features against those 6 plus 5 cross-market features. Regression uses the original 6. The classification start in 2009 is an explicit code restriction plus shared complete-case filtering.": "EDA 分析 14 个价量特征；分类比较 6 个价格特征与增加 5 个跨市场特征后的结果；回归使用原始 6 个特征。分类从 2009 年开始，还受到代码中的日期限制和完整样本筛选影响。",
    "EDA pool: 6,035 / 753 / 753 samples. Positive rates are 42.58% / 42.10% / 43.29%. These are not the main-classification model splits.": "EDA 的训练、验证、测试样本分别为 6,035、753、753 条；正类比例为 42.58%、42.10%、43.29%。这与主要分类模型的数据划分不同。",
    "Some features carry very similar information": "部分特征包含高度相似的信息",
    "Training correlations include 0.9755 for one-day and intraday return, and 0.9649 for 20-day volatility and mean intraday range. Correlation identifies redundancy; it does not establish a causal relationship.": "训练集中，单日收益与日内收益相关系数为 0.9755；20 日波动率与平均日内振幅为 0.9649。相关性提示信息重复，并不证明因果关系。",
    "Training-period Pearson correlations are small: all absolute values are below 0.077 for return and 0.084 for the class target. This alone does not rule out nonlinear relationships.": "训练期的皮尔逊相关系数较小：与收益率目标的绝对值均低于 0.077，与分类目标均低于 0.084；这不能排除非线性关系。",
    "Absolute and squared returns reveal persistence different from raw return autocorrelation. Overlapping rolling volatility windows also induce dependence. These descriptive results do not explain a particular model's errors by themselves.": "绝对收益和平方收益显示出不同于原始收益的持续性；重叠的滚动波动率窗口也会产生相关性。这些描述统计不能单独解释模型误差。",
    "**Method.** Shared dates and XGBoost settings: depth 1, min_child_weight 20, learning rate 0.03. Validation AUC selects rounds; validation balanced accuracy selects each decision threshold. Test data are used for reporting.": "**方法：**两组使用相同日期与 XGBoost 参数：深度 1、min_child_weight 为 20、学习率 0.03。用验证集 AUC 选择轮数，用验证集平衡准确率选择阈值；测试集仅用于报告结果。",
    "A modest ranking signal, with different metric outcomes": "排序能力略有提升，但各项指标表现不同",
    "Arm B improves AUC and balanced accuracy, but AP is slightly lower. Both arms' ordinary accuracy is below the 58.35% majority-class reference, illustrating why accuracy alone is inadequate.": "B 组的 AUC 和平衡准确率提高，但 AP 略降。两组普通准确率均低于 58.35% 的多数类基线，因此不能只看准确率。",
    "**Method.** XGBoost and Ridge share six price features and dates. XGBoost rounds are selected by validation MAE; Ridge's penalty and the supplemental MLP configuration are selected on validation data. Scalers are fitted on training data only. MLP is a regression model supplied by the supplementary Python implementation.": "**方法：**XGBoost 与 Ridge 使用相同的六个价格特征和日期。XGBoost 轮数依据验证集 MAE 选择；Ridge 正则强度及补充的 MLP 配置也依据验证集确定。标准化器只在训练集拟合。",
    "The lowest RMSE does not imply the lowest MAE": "RMSE 最低不代表 MAE 也最低",
    "MLP has the lowest RMSE among the three models, while every model's MAE is higher than the training-median constant benchmark. These results describe this historical holdout, not a guarantee of trading profitability.": "MLP 在三个模型中 RMSE 最低，但全部模型的 MAE 均高于训练集中位数常数基线。这只描述该历史测试集，不保证交易盈利。",
    "The main regression uses validation **MAE** to select rounds and reports RMSE **92.6746 bps**. Notebook 07 selects rounds by validation **RMSE** and reports **91.9011 bps**. They are separate saved experiments.": "主回归实验按验证集 **MAE** 选轮数，报告 RMSE **92.6746 基点**；Notebook 07 按验证集 **RMSE** 选轮数，报告 **91.9011 基点**。这是两个独立保存的实验。",
    "Main and control experiments are not interchangeable. MAE/RMSE are errors (lower is better); AUC/AP measure rankings (higher is better). Random-split variation is not a confidence interval for one fixed chronological test.": "主要实验与对照实验不能混为一谈。MAE/RMSE 越低越好，AUC/AP 越高越好。随机划分的波动不是固定时间测试集的置信区间。",
    "**Method.** Notebook 07 reuses one clean chronological baseline, adds t+1 intraday return for the intentional leakage case, and runs ten random assignments of the retained sample pool. All control classifiers use depth 3 and min_child_weight 5; regression rounds use validation RMSE.": "**方法：**Notebook 07 复用一个无泄露的时间划分基线；泄露实验额外加入 t+1 日内收益；随机划分实验重复十次。对照分类器采用深度 3、min_child_weight 为 5；回归轮数依据验证集 RMSE 选择。",
    "Future inputs create an inflated evaluation": "未来信息会抬高评估成绩",
    "On identical test dates, the leaked classifier's AUC rises from 0.5644 to 0.9084; regression RMSE falls from 91.9011 to 52.9871 bps. The random-split experiment answers a different question because the historical composition changes.": "在相同测试日期下，泄露特征使分类 AUC 从 0.5644 升至 0.9084，使回归 RMSE 从 91.9011 降至 52.9871 基点。随机划分还会改变各组的历史市场构成。",
    "**Method.** Classification trades at the validation-selected probability threshold. The standard regression strategies trade above a predicted +20 bps; separately saved variants use validation-selected return thresholds. DDQN combines three frozen seeds after validation selection. It uses 5,841 training samples from 1997-08-28 because of the 200-session moving-average window; validation/test remain 751/752.": "**方法：**分类策略采用验证集选定的概率阈值；常规回归策略在预测收益超过 +20 基点时交易，另有按验证集选阈值的已保存变体。DDQN 汇总三个固定随机种子；由于 200 日均线窗口，其训练样本从 1997-08-28 开始，共 5,841 条，验证与测试样本仍为 751、752 条。",
    "The benchmark and exposure matter": "基线与持仓比例同样重要",
    "Buy & Hold rises from open index 4,406.66 to 7,550.84: 71.35% gross, 71.18% net, with 19.25% maximum drawdown. MLP holds only 10 sessions. DDQN's three seed returns span 58.49% to 114.63%, so the vote result should be read alongside seed and cost sensitivity.": "买入并持有的指数开盘点位从 4,406.66 升至 7,550.84：毛收益 71.35%、净收益 71.18%、最大回撤 19.25%。MLP 只持仓 10 日。DDQN 三个随机种子的收益为 58.49% 至 114.63%，应结合种子波动和费用敏感性解读投票结果。",
    "**Method.** Standardize nine historical market features and fit three-cluster KMeans using data through 2020-11-11. Name clusters by their training-period 60-session momentum. Keep the fitted mapping fixed afterward. This is a diagnostic analysis, not a regime-switching trading policy.": "**方法：**将九个历史市场特征标准化，使用截至 2020-11-11 的数据拟合三类 KMeans，并根据训练期 60 日动量命名类别。之后保持映射固定；这是一项诊断分析，并非切换市场状态的交易策略。",
    "The market mix limits the comparison": "市场状态的样本构成限制了比较",
    "The shared test window is dominated by the Bull cluster. Eight Bear observations cannot support a stable performance comparison. Saved trading-by-state results attribute returns on a full timeline rather than simulate a new state-filtered strategy.": "共同测试区间以牛市类别为主；熊市仅有 8 条样本，无法稳定比较性能。按状态统计的交易结果来自完整时间线上的收益归因，并非重新模拟的状态筛选策略。",
    "The website reads frozen saved experiments. Deterministic charts, labels, and split assignments may be reconstructed from the original market data; models are never retrained. Exact source paths and SHA256 fingerprints are recorded in web/data/manifest.json.": "网页读取已保存的实验结果；部分图表、标签与数据划分可从原始行情确定性重建，不会重新训练模型。源文件路径和 SHA256 指纹记录在 web/data/manifest.json。",
    "The notebooks, code, and saved outputs can reflect different execution dates. The website fixes its sources explicitly instead of selecting the newest result directory automatically.": "Notebook、代码及结果可能保存于不同日期；网页明确指定数据来源，不会自动选取最新结果目录。",
    "These are the original reported outcomes. Controls here select saved rows; they do not rerun models. Classification and regression/DDQN use different test windows and are shown separately.": "这里展示原始实验报告的结果。控件只筛选已保存记录，不会重新运行模型。分类与回归/DDQN 使用不同测试区间，分别展示。",
    "Only the five saved fee levels are plotted; connecting lines are visual guides, not additional experiments.": "仅绘制已保存的五档费用；连线只是视觉辅助，不代表新增实验。",
    "LIVE BACKTEST · Buy & Hold is ready. Model strategies require original per-date predictions; existing model comparisons are in Saved strategy results.": "交互式回测已支持买入并持有。模型策略需要原始逐日预测；已有模型对比请查看“已保存的策略结果”。",
    "Select at least one strategy with overlapping test dates.": "请至少选择一个测试日期有交集的策略。",
    "DDQN replays the saved position path on its full original test interval. Changing fees does not retrain or adapt the policy. Arbitrary fresh-start DDQN subperiods are not supported by a position file alone.": "DDQN 只能在原始完整测试区间重放已保存的仓位路径。修改费用不会重新训练或调整策略；仅凭仓位文件无法从任意日期重新开始回测。",
    "Settings changed. The results below still use the last completed run; click Run Backtest to apply changes.": "设置已改变。下方仍显示上一次运行结果；点击“运行回测”应用新设置。",
    "Index opens · markers show execution dates, not signal dates": "指数开盘点位；标记表示实际执行日，而非信号日",
    "**Timing:** close-of-day signal → next-session open entry → following-session open settlement. Consecutive long signals keep the position. The final position is liquidated. Cash earns zero; positions are long or cash, with fractional exposure and no leverage.": "**交易时点：**当日收盘发出信号，下一交易日开盘入场，再下一交易日开盘结算。连续持有信号维持仓位，区间结束时平仓。现金收益为零，只做多或空仓，可按比例持仓，不使用杠杆。",
    "**Metrics:** Sharpe uses 252 sessions, sample standard deviation and zero risk-free rate. CAGR uses elapsed calendar days. Fees are deducted on actual portfolio value at each execution. Zero-variance Sharpe and undefined ratios display N/A. Drawdowns are sampled at settlement opens; intraday drawdowns are not measured.": "**指标：**夏普比率采用每年 252 个交易日、样本标准差及零无风险利率；年化收益按实际日历天数计算。每次执行按当时资产扣费。无法定义的指标显示“不适用”；回撤在结算日开盘计算，不包含日内回撤。",
    "**Evaluation:** date and threshold changes are exploratory analyses of previously examined test data. No threshold is optimized on the test set. No slippage, dividends, cash interest, or market impact are modeled.": "**评估：**日期和阈值调整属于对已观察测试数据的探索；未在测试集优化阈值。模拟未计入滑点、股息、现金利息或市场冲击。",
    "To add original artifacts without retraining, follow web/README.md. The importer validates date alignment, labels, units, and file hashes.": "如需加入原始预测文件，请参照 web/README.md；导入器会核验日期对齐、标签、单位与文件哈希，无需重新训练。",
    "Performance depends on exposure and costs": "收益取决于持仓与费用",
    "At 5 bps, DDQN vote returns 93.00% versus 71.18% for Buy & Hold. At 20 bps the saved outcomes are 70.64% and 70.67%. MLP's 24.79% return comes from only 10 held sessions; its 0.05% drawdown is not evidence of broad market stability.": "单边费用为 5 基点时，DDQN 投票收益为 93.00%，买入并持有为 71.18%；费用为 20 基点时，两者分别为 70.64% 和 70.67%。MLP 的 24.79% 收益仅来自 10 日持仓，其 0.05% 回撤不足以说明策略在各种市场中稳定。",
    "Original figure: Class A/B start later than the other strategies. This is a historical record, not a matched-window ranking. The image does not change with the controls above.": "原图中的分类 A/B 组比其他策略开始得更晚，因此不是同一时间窗口下的排名；上方控件不会改变这张历史图。",
    "Features are known at signal-day close. Entry and settlement are later trading sessions.": "特征在信号日收盘时已知；入场和结算发生在之后的交易日。",
    "Assignments are reconstructed deterministically from Notebook 07's existing rules. No model is fitted. Each collection remains internally date-sorted after random assignment.": "依据 Notebook 07 的既定规则确定性重建划分，不拟合模型。随机划分后各组内部仍按日期排序。",
    "For the selected test date, all training labels have already settled. Scaling, early stopping, and model choices must also respect their training/validation boundaries.": "对选定的测试日，全部训练标签已结算。标准化、早停及模型选择同样必须遵守训练和验证边界。",
    "Membership changes; dates stay ordered": "样本归属改变，组内日期仍有序",
    "Random assignment places later observations in training for earlier test dates. This violates this project's forward-prediction setting and changes the market composition of each set. It is distinct from explicitly inserting a future-valued feature.": "随机划分会把较晚观测放入较早测试日的训练集，违背本项目的前向预测设定，也会改变各组的市场构成。这与直接加入未来特征是两种不同问题。",
    "Same 752 test samples and XGBoost settings; the leaked feature is t+1 intraday return, unavailable at the t signal. Classification depth=3, min_child_weight=5. Regression rounds are selected by validation RMSE.": "两组使用相同的 752 条测试样本和 XGBoost 设置；泄露特征是 t+1 日内收益，在 t 日信号时尚不可知。分类深度为 3，min_child_weight 为 5；回归轮数依据验证集 RMSE 选择。",
    "More features, measured trade-offs": "增加特征后的收益与代价",
    "A paired comparison: the same 449 test dates, XGBoost depth 1, min_child_weight 20.": "配对对比：相同的 449 个测试日期，XGBoost 深度为 1，min_child_weight 为 20。",
    "The improvement is metric-dependent": "改进效果随指标而变化",
    "Cross-market inputs improve ROC-AUC, balanced accuracy and F1 in this paired holdout, while average precision decreases slightly. These are observed differences, not significance estimates.": "加入跨市场特征后，ROC-AUC、平衡准确率和 F1 上升，平均精确率略降。这些是该测试集上的观测差异，尚不能视为显著性结论。",
    "External features use assumed availability delays: one calendar day, or seven days for early Treasury observations, with at most seven-day forward filling. These are modeling assumptions, not verified release timestamps.": "外部特征采用假定的数据可用延迟：通常为一个日历日，早期国债数据为七日；最多向前填充七日。这些是建模假设，并非逐条核实的发布时间。",
    "Change the decision threshold without changing the underlying model or test set.": "调整决策阈值，同时保持模型和测试集不变。",
    "This is post-hoc sensitivity analysis on previously examined test data. The application does not choose an optimal test threshold.": "这是针对已观察测试数据的事后敏感性分析；网页不会在测试集上选择最优阈值。",
    "Too few observations for a stable comparison": "样本太少，无法稳定比较",
    "Nine historical features describe momentum, trend, volatility, drawdown, volume and range. Scaling and KMeans are fitted through 2020-11-11. Clusters are named by training-period mean 60-day momentum; these are relative statistical states, not forecasts of future markets.": "九个历史特征描述动量、趋势、波动率、回撤、成交量和振幅。标准化与 KMeans 使用截至 2020-11-11 的数据拟合，依据训练期平均 60 日动量命名聚类。这些是相对统计状态，不是对未来市场的预测。",
    "Original static timeline. Register the original states.csv to enable per-date hover and zoom; no clustering is refitted.": "当前显示原始静态时间线；登记原始 states.csv 后可按日悬停和缩放，不会重新拟合聚类。",
    "03 / Research Results": "03 / 研究结果", "01 / Quantitative Trading": "01 / 量化交易",
    "02 / Trustworthy Financial AI": "02 / 可信金融 AI",
    "Thirty years of market history": "三十年市场历史",
    "Keep the reference explicit": "明确比较基线",
    "Classification · paired features": "分类 · 配对特征实验",
    "Regression · error comparison": "回归 · 误差比较",
    "Arm B minus Arm A · higher is better · 449 shared samples": "B 组减 A 组 · 越高越好 · 449 条相同样本",
    "752 shared samples · lower is better · units: bps": "752 条相同样本 · 越低越好 · 单位：基点",
    "The notebook literature tables provide context from different labels, time periods and transaction-cost assumptions. The project's R² uses the test-set mean as its denominator reference; the Chun comparison reports out-of-sample R² against a 20-day moving-mean forecast. They are not the same statistic. No literature model is reproduced by this website.": "Notebook 中的文献表使用不同标签、时段和交易费用假设，仅供参考。本项目的 R² 以测试集均值为基准；Chun 文献的样本外 R² 以 20 日移动均值预测为基准，两者不能直接比较。网页没有复现文献模型。",
    "Original chart contains different start dates for classification and other strategies. It is not a common-window ranking and does not respond to the cohort selector.": "原图中分类策略和其他策略起始日期不同，不能作为相同区间的排名；切换样本组不会改变此图。",
    "Mean consecutive sessions · full historical state sequence": "完整历史状态序列的平均连续交易日数",
    "Saved experiment results": "已保存的实验结果",
    "Follow the information clock": "遵守信息可用时点",
    "Two different experiments": "两种不同的实验",
    "Source: Notebook 07 · validation_experiments/20261123_220656_137184. Main-classification results on 449 samples belong to a separate experiment.": "来源：Notebook 07 · validation_experiments/20261123_220656_137184。449 条样本的主分类结果属于另一项实验。",
    "One score. Different decisions.": "相同分数，不同决策。",
    "Performance across market states": "不同市场状态下的表现",
    "Notebook 09 · frozen three-cluster KMeans · training cutoff 2020-11-11": "Notebook 09 · 固定的三类 KMeans · 训练截止 2020-11-11",
    "Saved 5 bps results · returns attributed to the selected state on the full timeline": "已保存的 5 基点费用结果 · 在完整时间线上对选定状态进行收益归因",
    "Non-selected states contribute zero attributed return; dates are not stitched together. Common-date attribution crops existing histories and does not reset initial positions or fees. It is not a new, fair-start regime-timing backtest.": "未选状态的归因收益记为零，日期不会拼接。共同日期的收益归因只是截取已有历史记录，不会重设初始仓位或费用；它不是重新开始的市场状态择时回测。",
    "Source: fusion/09_regime/20261124_151855_395553. Original-test results may cover different model windows; common-date rows use 449 shared signal dates.": "来源：fusion/09_regime/20261124_151855_395553。原始测试结果可能覆盖不同模型区间；共同日期记录使用 449 个相同信号日。",
    "A deployable temporal order": "符合前向预测的时间顺序",
    "The 14 EDA features are a separate analysis set. No saved results exist for arbitrary feature subsets. The 2009 start also reflects an explicit date filter in code and complete-case alignment, not only external data coverage.": "14 个 EDA 特征用于单独分析；没有任意特征子集的已保存实验结果。分类从 2009 年开始也与代码中的日期筛选和完整样本对齐有关。",
    "Original probability files are required": "需要原始逐日概率文件",
    "The repository includes summary scores, not the per-date probabilities needed to recompute a confusion matrix. Add the original Class A/B test_predictions.csv files using the bundled importer. No replacement probabilities are generated.": "仓库包含汇总指标，但没有重算混淆矩阵所需的逐日预测概率。可用导入器登记原始 A/B 组 test_predictions.csv；网页不会生成替代预测。",
    "These are fixed saved metrics at validation-selected thresholds, not results of the disabled slider.": "这些是验证集阈值下的固定已保存指标，并非禁用滑块计算的结果。",
    "These score-based metrics are invariant to the slider. Undefined ratios display N/A rather than an invented zero.": "基于分数的指标不会随阈值滑块改变。无法定义的比率显示“不适用”，不会填造为零。",
}

# Dynamic labels contain dates, strategy names or numeric values. Translate the
# fixed surrounding words while leaving those values and internal keys intact.
FRAGMENTS = {
    "EVIDENCE ·": "实验依据 ·", "Source:": "来源：", "Signal dates:": "信号日：",
    "APPLIED RUN": "当前结果", "holding intervals": "个持有区间",
    "bps per side": "基点/单边", "all strategies start in cash": "所有策略从空仓开始",
    "Initial ": "初始资金 ", "After entry and exit fees": "已扣除入场和退出费用",
    "Buy & Hold": "买入并持有", "executions:": "执行日期：",
    "CAGR · actual calendar days": "年化收益 · 按实际日历天数计算",
    "Includes the initial capital": "包括初始资金",
    "probability threshold": "概率阈值", "predicted return threshold": "预测收益率阈值",
    "single-side executions": "次单边交易", "completed round trips": "笔已完成的往返交易",
    "Win rate is based on completed, fee-adjusted round trips.": "胜率按扣费后已完成的往返交易计算。",
    "Original strategy counts are single-side executions.": "原始策略的交易次数按单边执行计数。",
    "Return ≤ +0.20%": "收益率 ≤ +0.20%", "Return > +0.20%": "收益率 > +0.20%",
    "A · 6 price features": "A 组 · 6 个价格特征",
    "B · 6 price + 5 cross-market": "B 组 · 6 个价格特征 + 5 个跨市场特征",
    "XGBoost A · 6 features": "XGBoost A 组 · 6 个特征",
    "XGBoost B · 11 features": "XGBoost B 组 · 11 个特征",
    "XGBoost · Class A": "XGBoost · 分类 A 组", "XGBoost · Class B": "XGBoost · 分类 B 组",
    "XGBoost · Regression": "XGBoost · 回归", "DDQN · Saved policy replay": "DDQN · 已保存策略重放",
    "Class A vs Class B": "分类 A 组对比 B 组",
    "XGBoost vs Ridge vs MLP": "XGBoost、Ridge 与 MLP",
    "Clean vs leaked features": "正常特征与泄露特征",
    "Chronological vs random": "时间划分与随机划分",
    "Random ranking reference": "随机排序参考线",
    "Normal reference:": "正态分布参考：", "Regression training period": "回归训练期",
    "Most common state": "占比最高的状态", "Smaller evaluation subset": "较小的评估子集",
    "Metrics suppressed below 20": "少于 20 条时不报告指标",
    "Always predict class 0": "始终预测负类", "Test-mean reference": "测试集均值基线",
    "bps · lower is better": "基点 · 越低越好",
    "bps · lower than all three models": "基点 · 低于三个模型",
    "Post-hoc intersection": "事后取日期交集",
    "Single-side trades": "单边交易次数",
    "Fixed test set": "固定测试集", "Precision / recall balance": "精确率与召回率的综合",
    "Signals are not executed trades": "信号数不等于实际交易次数",
    "Training-period": "训练期", "full historical state sequence": "完整历史状态序列",
}


def zh(value):
    if not isinstance(value, str):
        return value
    if value in TEXT:
        return TEXT[value]
    if value in LONG:
        return LONG[value]
    match = re.fullmatch(r"(\d{2}) · (.+)", value)
    if match and match.group(2) in TEXT:
        return f"{match.group(1)} · {TEXT[match.group(2)]}"
    for english, chinese in sorted(FRAGMENTS.items(), key=lambda item: len(item[0]), reverse=True):
        value = value.replace(english, chinese)
    return value


def display_frame(value):
    """Translate a rendered copy; never alter CSVs, frames used by models or downloads."""
    if isinstance(value, pd.DataFrame):
        frame = value.rename(columns=zh).copy()
        for column in frame.select_dtypes(include=["object", "string"]).columns:
            frame[column] = frame[column].map(zh)
        return frame
    if hasattr(value, "data") and isinstance(value.data, pd.DataFrame):
        clone = value._copy(deepcopy=True)
        clone.data = display_frame(value.data)
        return clone
    return value


class ChineseUI:
    def __init__(self, target):
        self._target = target

    def __enter__(self):
        self._target.__enter__()
        return self

    def __exit__(self, *args):
        return self._target.__exit__(*args)

    def __getattr__(self, name):
        attr = getattr(self._target, name)
        if name in {"sidebar"}:
            return ChineseUI(attr)
        if name in {"columns", "tabs"}:
            @wraps(attr)
            def containers(items, *args, **kwargs):
                if name == "tabs":
                    items = [zh(x) for x in items]
                return [ChineseUI(item) for item in attr(items, *args, **kwargs)]
            return containers
        if name in {"container", "expander", "form"}:
            @wraps(attr)
            def container(*args, **kwargs):
                if name == "expander" and args:
                    args = (zh(args[0]), *args[1:])
                return ChineseUI(attr(*args, **kwargs))
            return container
        if name in {"caption", "markdown", "info", "error", "warning", "success", "write"}:
            @wraps(attr)
            def message(value, *args, **kwargs):
                return attr(zh(value), *args, **kwargs)
            return message
        if name in {"radio", "selectbox", "multiselect", "select_slider"}:
            @wraps(attr)
            def choice(label, *args, **kwargs):
                original = kwargs.get("format_func", str)
                kwargs["format_func"] = lambda value: zh(original(value))
                return attr(zh(label), *args, **kwargs)
            return choice
        if name in {"slider", "number_input", "date_input", "button", "form_submit_button",
                    "download_button", "link_button", "text_input", "checkbox"}:
            @wraps(attr)
            def labelled(label, *args, **kwargs):
                return attr(zh(label), *args, **kwargs)
            return labelled
        if name == "dataframe":
            @wraps(attr)
            def dataframe(value, *args, **kwargs):
                return attr(display_frame(value), *args, **kwargs)
            return dataframe
        if name == "plotly_chart":
            @wraps(attr)
            def plotly_chart(fig, *args, **kwargs):
                fig = go.Figure(fig)
                for trace in fig.data:
                    if trace.name:
                        trace.name = zh(trace.name)
                    for axis in ("x", "y"):
                        vals = getattr(trace, axis, None)
                        if vals is not None and len(vals) and isinstance(vals[0], str):
                            setattr(trace, axis, [zh(x) for x in vals])
                for axis in (fig.layout.xaxis, fig.layout.yaxis):
                    if axis.title and axis.title.text:
                        axis.title.text = zh(axis.title.text)
                return attr(fig, *args, **kwargs)
            return plotly_chart
        return attr


st = ChineseUI(_st)
