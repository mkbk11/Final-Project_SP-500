# S&P 500 Research Lab

**1996–2026 · 7,547 个交易日 · 9 份 Notebook · 9 项补充检验**

[在线演示](https://sp500-research-lab.streamlit.app/)　[研究笔记](notebooks/)　[报告与演示文稿](submit/)　[实验对照表](experiments/ablation/summary.csv)　[版本说明](CHANGELOG.md)　[引用](CITATION.cff)

在交易日收盘时，已知的价格和跨市场信息能在多大程度上预测下一个开盘到再下一个开盘的收益？本项目从标普 500 日线出发，把预测、时间顺序验证和交易回测放在同一套交易日期上检查。

## 主要发现

| 研究问题 | 测试范围 | 保存结果 |
| --- | --- | --- |
| 跨市场特征有帮助吗？ | 449 个相同信号日 | XGBoost 的 ROC-AUC 从 0.5426 升至 0.5576，平均精确率从 0.4631 降至 0.4602。 |
| 哪种回归模型误差更低？ | 752 个相同信号日 | MLP 的 RMSE 最低，为 91.43 bp。按 MAE 比较，训练集中位数基线的 62.05 bp 优于三个模型。 |
| 未来信息会怎样影响结果？ | 752 个对照样本 | 人为加入未来特征后，分类 AUC 从 0.5644 升至 0.9084，说明泄漏会夸大表现。 |
| 把预测变成策略后表现如何？ | 752 个交易区间，每边费用 5 bp | DDQN 投票策略累计净收益 93.00%，买入持有 71.18%。三个单种子策略从 58.49% 到 114.63%，结果对训练过程敏感。 |

![分类 AUC 和 AP，以及 XGBoost 与 Ridge 的回归误差](output/final_comparison/20261123_221511_421092/comparison.png)

图中展示原始 A/B 对照。查看[含 MLP 和常数基线的完整回归表](output/fusion/06_mlp_comparison/20261124_151203_182311/mlp_comparison.csv)或[策略结果](output/fusion/08_trading/20261124_151710_916960/trading_metrics.csv)。1 bp 等于 0.01%。各项结果来自历史样本。449 日与 752 日的累计收益不能直接排名。

## 从数据到回测

收盘后发出信号，次日开盘入场，再下一交易日开盘结算。回归目标为 `Open[t+2] / Open[t+1] − 1`，分类正例要求该收益严格大于 0.2%。模型按时间划分训练、验证、测试，并剔除标签跨过边界的样本。

~~~mermaid
flowchart TD
    A["01 清洗行情与检查交易日"] --> B["02 构建特征与标签"]
    B --> C["03 探索性分析"]
    B --> D["04 XGBoost 分类"]
    B --> E["05 XGBoost、Ridge、MLP 回归"]
    D --> F["06 同期模型与基线对照"]
    E --> F
    B --> G["07 数据泄漏和随机划分实验"]
    D --> H["08 交易成本与 Double DQN"]
    E --> H
    H --> I["09 分市场状态评估"]
    F -.-> J["补充实验与跨指数复核"]
    G -.-> J
~~~

## 复现

**只查看结果**　打开[网页](https://sp500-research-lab.streamlit.app/)或按[本地启动说明](web/快速开始.md)运行。网页使用固定数据，训练和网页采用独立环境。

**按章学习**　在仓库根目录用 Python 3.12 创建环境。使用 VS Code 或已有 Jupyter 客户端选择该内核，按下表顺序逐份运行。Notebook 包含训练和校验代码，无需先执行其他 Python 脚本。

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
$env:OMP_NUM_THREADS = "4"
~~~

| 顺序 | Notebook | 输出 |
| --- | --- | --- |
| 01–03 | [数据预处理](notebooks/01_data_preprocessing.ipynb) · [特征工程](notebooks/02_feature_engineering.ipynb) · [探索性分析](notebooks/03_feature_analysis.ipynb) | 清洗数据、特征、分区和图表 |
| 04–05 | [分类](notebooks/04_classification_training.ipynb) · [回归与 MLP](notebooks/05_regression_training.ipynb) | 模型、阈值和逐日预测 |
| 06–07 | [模型比较](notebooks/06_compare_results.ipynb) · [验证实验](notebooks/07_validation_experiments.ipynb) | 五行回归对照表和 24 组控制实验 |
| 08–09 | [交易回测](notebooks/08_trading_evaluation.ipynb) · [市场状态](notebooks/09_market_regime_analysis.ipynb) | 成本敏感性、种子差异和分状态表现 |

**命令行复现**　以下命令使用已激活的研究环境。入口在独立进程中执行同一份 Notebook 源码，保留已保存的课堂输出。完整训练需要 PyTorch，使用 CPU。

~~~bash
python python/verify_experiments.py
python run_sp500.py --plan
python run_sp500.py
python python/verify_experiments.py --compare
~~~

可用 `--stages 01 02 04 05 06` 只跑核心预测与比较，用 `--skip-literature` 跳过论文对照单元。每次完成 02 会开始新批次。后续阶段必须使用当前批次结果。详见[运行记录与故障处理](docs/results.md)。

## 补充实验

[九项补充检验](experiments/ablation/)涵盖特征消融、不同训练损失、滚动窗口、跨指数复核和本地语言模型。六期前推测试中，跨市场特征使 AUC 平均提高 0.0082，配对差值的 95% 区间为 [−0.0075, 0.0231]，尚不能确认增益稳定。网页研究成果的 04–07 章提供相应对照和原报告链接。

## 数据与文件

- [data](data/) 保存 [Yahoo Finance 标普 500 日线](https://finance.yahoo.com/quote/%5EGSPC/history/)、VIX、美债收益率、美元指数和 WTI 数据。样本从 1996-11-13 至 2026-11-12。备选序列单独放在 [alternatives](data/market/alternatives/)。
- [output](output/) 保存网页采用的表格和图形。[web](web/) 包含 Streamlit 入口、数据清单及测试。
- [python](python/) 提供实验文件验证、单元同步和完整性测试。[docs](docs/) 包含[预处理讲解](docs/preprocessing.md)和[复现说明](docs/results.md)。
- [submit](submit/) 包含课程报告、演示文稿和 [A0 海报](submit/Poster/)。

## 项目成员

| 成员 | 主要职责与贡献 |
| --- | --- |
| **Wang Hongjie** | 负责核心研究流程搭建，负责数据预处理、特征工程、预测模型及可信评估实验；负责Streamlit网页的搭建与部署；承担报告主体撰写、实验结果核对、 PPT 整合和 Poster 制作，统筹各模块衔接及最终成果的一致性检查。 |
| Dong Zeying | 负责 Double DQN 交易策略相关工作，参与核心研究流程搭建、研究方向确定，协助相关实验及网站、报告的优化。 |
| Wang Kun | 负责探索性数据分析，包括收益率分布、自相关与特征相关性分析，参与研究方向确定，协助搭建研究流程以及相关结果整理。 |
| Fang Yuyang | 负责 PPT 的制作，参与数据处理和预测模型实现与对比实验，协助相关实验。|
| Rong Jiaqi | 参与探索性数据分析与 DQN、 Double DQN 交易策略相关工作，协助结果分析。 |
| Li Yanyi | 参与数据预处理、预测模型相关工作，负责市场状态分析及相关结果整理。 |

注：本表记录项目实施过程中的实际职责；课堂演讲分工按展示内容另行安排。

## 授权与引用

小组原创代码适用 [MIT License](LICENSE)。数据、校徽、报告、演示文稿和海报等材料的权利范围见 [NOTICE](NOTICE.md)。引用项目请使用 [CITATION.cff](CITATION.cff)，并注明所用版本和实验批次。

> Wang, H., Dong, Z., Wang, K., Fang, Y., Rong, J., & Li, Y. (2026). *S&P 500 Research Lab* (Version 1.0.0) [Computer software]. GitHub. https://github.com/mkbk11/Final-Project_SP-500
