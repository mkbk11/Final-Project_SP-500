# S&P 500 短期收益预测
**G04 · 数据科学开源工具期末项目**

[在线演示](https://sp500-research-lab.streamlit.app/) · [GitHub 仓库](https://github.com/mkbk11/Final-Project_SP-500) · [研究笔记](notebooks/) · [实验对照表](experiments/ablation/summary.csv) · [报告、PPT 与海报](submit/)

| 编号 | 成员 | 主要职责与贡献 |
| --- | --- | --- |
| 24 | **Wang Hongjie** | 负责核心研究流程搭建，负责数据预处理、特征工程、预测模型及可信评估实验；负责Streamlit网页的搭建与部署；承担报告主体撰写、实验结果核对、 PPT 整合和 Poster 制作，统筹各模块衔接及最终成果的一致性检查。 |
| 28 | Dong Zeying | 负责 Double DQN 交易策略相关工作，参与核心研究流程搭建、研究方向确定，协助相关实验及网站、报告的优化。 |
| 27 | Wang Kun | 负责探索性数据分析，包括收益率分布、自相关与特征相关性分析，参与研究方向确定，协助搭建研究流程以及相关结果整理。 |
| 26 | Fang Yuyang | 负责 PPT 的制作，参与数据处理和预测模型实现与对比实验，协助相关实验。|
| 7 | Rong Jiaqi | 参与探索性数据分析与 DQN、 Double DQN 交易策略相关工作，协助结果分析。 |
| 13 | Li Yanyi | 参与数据预处理、预测模型相关工作，负责市场状态分析及相关结果整理。 |



## 运行

以下命令适用于含有 `pyproject.toml` 和 `main.py` 的**课程提交包**。如果从 GitHub 下载的版本使用 `run_sp500.py`，请按[仓库运行说明](https://github.com/mkbk11/Final-Project_SP-500#readme)操作。只想查看结果可直接打开[在线演示](https://sp500-research-lab.streamlit.app/)。

解压后进入项目根目录，安装 [uv](https://docs.astral.sh/uv/) 后执行以下命令。首次同步需要联网获取 Python 3.12 和依赖。训练数据随包提供，主流程使用 CPU，无需 GPU、API 密钥或外部行情服务。

```bash
uv sync
uv run main.py
```

程序依次执行 01–09 的 Notebook 代码单元，输出阶段进度、模型指标和结果目录。完整运行包含 24 组验证实验和多种子 DDQN 训练，耗时取决于 CPU。成功后应看到 `Finished 01, 02, 03, 04, 05, 06, 07, 08, 09`。

| 目标 | 命令 |
| --- | --- |
| 校验随包数据、表格和 Notebook 结构 | `uv run python/verify_experiments.py` |
| 只运行预测与模型比较 | `uv run main.py --stages 01 02 04 05 06` |
| 打开 JupyterLab | `uv run jupyter lab` |
| 完整运行后核对五张结果表 | `uv run python/verify_experiments.py --compare` |

### 按 Notebook 运行

在 JupyterLab 中选择项目内核，按编号依次执行每份 Notebook 的全部单元。**每次运行 02 都会开启新批次**，后续训练和评估需使用该批次重新运行。无需另行启动网页。

| 阶段 | Notebook | 主要输出 |
| --- | --- | --- |
| 01–03 | [数据预处理](notebooks/01_data_preprocessing.ipynb) · [特征工程](notebooks/02_feature_engineering.ipynb) · [探索性分析](notebooks/03_feature_analysis.ipynb) | 清洗后的行情、特征与标签、样本划分和探索图表 |
| 04–05 | [XGBoost 分类](notebooks/04_classification_training.ipynb) · [XGBoost、Ridge 与 MLP 回归](notebooks/05_regression_training.ipynb) | 训练好的模型、分类阈值和逐日预测 |
| 06–07 | [模型比较](notebooks/06_compare_results.ipynb) · [可信评估](notebooks/07_validation_experiments.ipynb) | 同期模型与常数基线对照、未来信息泄漏和随机划分实验 |
| 08–09 | [交易回测](notebooks/08_trading_evaluation.ipynb) · [市场状态分析](notebooks/09_market_regime_analysis.ipynb) | 成本敏感性、DDQN 种子差异和分市场状态表现 |

## 预期结果

原始行情来自 [Yahoo Finance 标普 500 指数（^GSPC）](https://finance.yahoo.com/quote/%5EGSPC/history/)，覆盖 1996-11-13 至 2026-11-12。模型在第 `t` 个交易日收盘后生成信号，次日开盘入场，再下一交易日开盘结算。

- **回归**预测持有期收益率 `Open[t+2] / Open[t+1] - 1`。
- **分类**仅将收益率严格大于 0.2% 的样本记为正类。
- **时间划分**按日期先后划分训练集、验证集和测试集，剔除结算日期跨越分区边界的样本。

| 实验 | 随包参考结果 | 结果文件 |
| --- | --- | --- |
| 04、06 分类 | 在 449 个共同信号日上，XGBoost 从 6 项基础特征（A）扩展到 11 项特征（B）后，ROC-AUC 从 0.5426 升至 0.5576，平均精确率（AP）从 0.4631 降至 0.4602。 | [分类对照表](output/final_comparison/20261123_221511_421092/classification_comparison.csv) |
| 05、06 回归 | 在 752 个共同信号日上，MLP 的 RMSE 最低，为 91.43 bp。按 MAE 比较，以训练集收益中位数作固定预测的误差为 62.05 bp，低于三个学习模型。 | [回归模型与常数基线](output/fusion/06_mlp_comparison/20261124_151203_182311/mlp_comparison.csv) |
| 07 可信评估 | 在另设的 752 个测试样本上，故意加入次日收盘后才知道的日内收益，分类 AUC 从 0.5644 升至 0.9084。该变量直接透露了部分目标收益。 | [泄漏实验](output/validation_experiments/20261123_220656_137184/experiment1_metrics.csv) |
| 08 交易策略 | 在 752 个持有区间内，单边成本为 5 bp 时，DDQN 投票策略累计净收益为 93.00%，买入持有为 71.18%。成本升至 20 bp 时，两者分别为 70.64% 和 70.67%。 | [策略对照表](output/fusion/08_trading/20261124_151710_916960/trading_metrics.csv) |
| 09 市场状态 | 与 A 组相比，B 组在牛市的 AUC 从 0.5532 升至 0.5790，在震荡市从 0.5177 降至 0.4449。熊市仅有 8 个样本，未报告 AUC。 | [分状态预测结果](output/fusion/09_regime/20261124_151855_395553/prediction_by_state.csv) |

**如何解读**　1 bp 等于 0.01%。主分类和泄漏实验的样本范围及模型设置不同，AUC 应在各自实验内比较。449 日与 752 日的累计收益也不宜直接排名。历史测试区间曾在开发中被查看，以上结果仅用于探索性分析。

**复现差异**　07 的十次随机划分使用种子 42–51。DDQN 使用种子 42、43、44，单边成本为 5 bp 时，三个单独训练的策略累计净收益介于 58.49% 和 114.63% 之间。投票策略按多数意见决定每日仓位。其他主要随机过程使用种子 42。硬件与数值库差异可能影响重训结果，可用 `--compare` 定位差异所在的表格和指标。

## 补充实验

[九项补充实验](experiments/ablation/summary.csv)涵盖特征消融、跨市场与宏观信息、训练损失、滚动窗口、跨指数复核、语言模型评分、样本划分和跨期稳定性。06 读取已保存的汇总表，主流程不会重新训练这些独立实验。

| 研究问题 | 前推验证结果 |
| --- | --- |
| 基础模型的分类和回归表现能否跨期保持？ | 使用 6 项基础特征时，10 期平均 AUC 为 0.5538，9 期高于 0.5。同期回归模型仅有 1 期的 MAE 低于训练集中位数基线。 |
| 新增 5 项跨市场特征是否持续有效？ | 在另一组 6 期实验中，平均 AUC 提高 0.0082，仅 3 期改善。配对差值的 95% 区间为 [−0.0075, 0.0231]，尚无充分证据表明增益稳定。 |

## 文件说明

- `data/` 提供标普 500、VIX、美债收益率、美元指数和 WTI 数据。01、02 生成清洗表与建模特征。
- `output/` 保留课程参考结果。每次运行生成新目录，可通过 `output/runs/<批次号>/` 中的索引查找模型与图表。
- `python/` 提供实验文件校验与共享单元检查。命令行和 Jupyter 使用同一套模型代码。
- [课程材料](submit/) 包含报告、演示文稿和海报。