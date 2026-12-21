# S&P 500 数据科学课程项目

本项目以 1996-11-13 至 2026-11-12 的标普 500 日线为样本，研究特征工程、短期收益预测、可信评估和交易策略表现。

[在线演示](https://sp500-research-lab.streamlit.app/) · [网页启动](web/快速开始.md) · [阅读 Notebook](notebooks/) · [课程提交材料](submit/)

## 目录导航

| 目录或入口 | 内容 |
| --- | --- |
| [notebooks/](notebooks/) | 01–09 的源码、说明、图表与已保存输出 |
| [python/](python/) 与 [run_sp500.py](run_sp500.py) | 批量复现、MLP 补充训练、论文对照与同步工具 |
| [data/](data/) | raw 保存指数原始数据，market 保存跨市场数据，market/alternatives 仅供备选 |
| [output/](output/) | 网页使用的固定结果与本地复跑目录，详见[结果说明](docs/results.md) |
| [experiments/ablation/](experiments/ablation/) | 消融、稳定性、跨指数复核和本地大模型特征 |
| [web/](web/) | Streamlit 网页、快照清单与自动化测试，部署入口为 web/app.py |
| [submit/](submit/) | 课程报告、演示文稿和[海报及制作脚本](submit/Poster/) |
| [docs/](docs/) | [预处理代码说明](docs/preprocessing.md)与结果管理说明 |

## 研究任务

在交易日 `t` 收盘后，仅使用当时已知的信息预测 `t+1` 开盘入场、`t+2` 开盘退出的收益：

- 回归：`Open[t+2] / Open[t+1] - 1`。
- 分类：该收益**严格大于 0.002**（0.2%）为 1，否则为 0。
- 训练、验证、测试按时间顺序划分；剔除标签跨越分界的样本。分类 A/B 比较使用相同样本日期，A 为 6 项价格特征，B 额外加入 5 项跨市场特征。


## 成员职责与贡献

| 成员 | 主要职责与贡献 |
| --- | --- |
| **Wang Hongjie** | 负责核心研究流程搭建，负责数据预处理、特征工程、预测模型及可信评估实验；负责Streamlit网页的搭建与部署；承担报告主体撰写、实验结果核对、 PPT 整合和 Poster 制作，统筹各模块衔接及最终成果的一致性检查。 |
| Dong Zeying | 负责 Double DQN 交易策略相关工作，参与核心研究流程搭建、研究方向确定，协助相关实验及网站、报告的优化。 |
| Wang Kun | 负责探索性数据分析，包括收益率分布、自相关与特征相关性分析，参与研究方向确定，协助搭建研究流程以及相关结果整理。 |
| Fang Yuyang | 负责 PPT 的制作，参与数据处理和预测模型实现与对比实验，协助相关实验。|
| Rong Jiaqi | 参与探索性数据分析与 DQN、 Double DQN 交易策略相关工作，协助结果分析。 |
| Li Yanyi | 参与数据预处理、预测模型相关工作，负责市场状态分析及相关结果整理。 |

注：本表记录项目实施过程中的实际职责；课堂演讲分工按展示内容另行安排。


## 环境与一键复现

总入口要求 **Python 3.12**。在 SP500 主目录打开 PowerShell：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe run_sp500.py --plan
.\.venv\Scripts\python.exe run_sp500.py
```

`requirements.txt` 固定了项目脚本使用的依赖版本，也包含打开 Notebook 所需的 `ipykernel`。使用 VS Code 或 Jupyter 打开 Notebook 时，选择刚创建的 `.venv` 作为内核。复现原实验时，请在启动 Jupyter 前设置 OMP_NUM_THREADS=4。总入口会自动设置该值。项目中的 Double DQN 使用 PyTorch；代码按 CPU 运行，无须 GPU。完整执行含多组模型训练，08 阶段可能耗时较长。

总入口从 `data/raw/sp500_daily_1996-11-13_to_2026-11-12_raw.json` 开始，按 01–09 顺序运行，并在 05 后训练补充的 MLP。默认还会执行四个论文指标对照脚本。出现错误时入口立即停止；已经生成的数据和带时间戳的输出保留在 `data/` 与 `output/`。

## 流程与文件

| 阶段 | notebooks/ 下的 Notebook 与 `python/` 下同名 `.py` | 主要内容 |
| --- | --- | --- |
| 01 | [01_data_preprocessing](notebooks/01_data_preprocessing.ipynb) | 原始 JSON、交易日检查、清洗和时间分区 |
| 02 | [02_feature_engineering](notebooks/02_feature_engineering.ipynb) | 价格与跨市场特征、标签、模型输入 |
| 03 | [03_feature_analysis](notebooks/03_feature_analysis.ipynb) | EDA、相关性、收益尾部与自相关 |
| 04 | [04_classification_training](notebooks/04_classification_training.ipynb) | XGBoost 分类 A/B 对比 |
| 05 | [05_regression_training](notebooks/05_regression_training.ipynb) | XGBoost 回归与 Ridge 对比 |
| 补充 MLP | `python/mlp_extension.py` | 验证集选型，生成 08、09 所需的 MLP 预测 |
| 06 | [06_compare_results](notebooks/06_compare_results.ipynb) | 分类与回归结果汇总 |
| 07 | [07_validation_experiments](notebooks/07_validation_experiments.ipynb) | 时间划分与数据泄露验证 |
| 08 | [08_trading_evaluation](notebooks/08_trading_evaluation.ipynb) | 交易成本、策略指标、Double DQN |
| 09 | [09_market_regime_analysis](notebooks/09_market_regime_analysis.ipynb) | 市场状态与分状态表现 |

当前 9 个 Notebook **没有 MLP 训练单元**，但 08、09 要读取 MLP 预测。因此总入口在 05 后执行 `python/mlp_extension.py`，沿用项目旧版 Python 流程的设置，在训练集拟合标准化器，用验证集选择模型。`python/literature_04.py`、`literature_05.py`、`literature_08.py`、`literature_09.py` 对应 Notebook 中的论文对照单元；对照表使用论文中记录的指标，不会重新训练外部论文模型。

## 分阶段运行

```powershell
.\.venv\Scripts\python.exe run_sp500.py --stages 01 02 03
.\.venv\Scripts\python.exe run_sp500.py --skip-literature
.\.venv\Scripts\python.exe run_sp500.py --stages 08 09 --skip-literature
```

`--stages` 按编号顺序运行所选阶段，要求未选择的前置阶段已经产生数据。只运行 08、09 需要先在本地完成 01、02、04、05 和 MLP，程序会读取当前的 `output/fusion/mlp_latest.json` 和最近完成的分类结果；如需**同一轮完整复现**，使用不带参数的默认命令。`--skip-literature` 只跳过论文对照表，不跳过训练、交易或市场状态分析。

## Notebook 与脚本同步

`python/` 中的编号脚本保留对应 Notebook 的代码单元顺序与说明，生成时不会复制 Notebook 已保存的输出或图片附件。可从仓库根目录或 notebooks/ 启动内核。修改 Notebook 后，先刷新脚本；总入口也会在运行前检查两者是否一致：

```powershell
.\.venv\Scripts\python.exe python\sync_notebooks.py
.\.venv\Scripts\python.exe python\sync_notebooks.py --check
```

`data/raw/`、`data/market/` 保存原始和跨市场输入；`data/processed/`、`data/features/`、`data/model_splits/` 和 `output/` 保存运行产物。查看结果时以本轮新建的时间戳目录为准，避免混用旧实验。
