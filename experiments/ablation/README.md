# 补充实验

[对照表](summary.csv)收录九项历史检验。[06 模型比较](../../notebooks/06_compare_results.ipynb)和网页研究成果页都提供入口。每一行只在该实验的样本、时间和成本设置内比较。

| 关联章节 | 问题 | 报告 |
| --- | --- | --- |
| 04 分类 | 增加特征是否改善排序，换指数后是否仍有效？ | [价格消融](消融结果.md) · [跨市场与宏观](分类跨市场宏观/分类对照结果.md) · [纳斯达克复核](分类跨市场宏观/B组冻结复核/B组跨指数复核结果.md) |
| 05 回归 | 更换损失函数、时间窗口或目标指数后，误差如何变化？ | [损失对照](回归改进对照.md) · [滚动窗口](滚动窗口特征复跑.md) · [Russell 2000](冻结复核/冻结复核结果.md) |
| 06 比较 | 语言模型评分能否补充价格历史？ | [Qwen 特征](大模型辅助实验/大模型对比结果.md) |
| 07 验证 | 划分方式和时间区间如何影响结论？ | [划分对照](划分方法对比.md) · [跨期稳定性](模型稳定性检验.md) |

## 如何解读

六期前推测试中，跨市场特征使平均 AUC 从 0.5490 提升至 0.5572，但配对差值的 95% 区间跨过零。十期稳定性检验中，分类 AUC 有九期高于 0.5，回归 MAE 只有一期优于常数基准。两项检验使用不同时间窗口，分别回答特征增益和跨期稳定性问题。

单独消融使用 754 个测试样本，主流程分类和回归分别使用 449 和 752 个样本。语言模型实验仅有 216 个测试样本。不同实验之间不能按指标大小直接排名。

## 复跑

建议在独立的项目副本中复跑，部分脚本会更新同目录下的报告、设置和预测。发布版对照表保留原始结果。复跑后可将新报告与发布版逐项比较。以下命令从仓库根目录执行。

~~~powershell
python -m pip install -r experiments/ablation/requirements.txt
cd experiments/ablation
python run_ablation.py
python compare_splits.py
python check_stability.py
python compare_regression.py
python compare_rolling_features.py
python classify_macro_market.py
~~~

- [特征消融](消融结果.md)、[时间划分](划分方法对比.md)、[稳定性](模型稳定性检验.md)、[回归对照](回归改进对照.md)和[滚动窗口](滚动窗口特征复跑.md)分别记录各组比较。滚动窗口脚本会读取已有的回归冻结设置。
- [宏观与跨市场分类](分类跨市场宏观/分类对照结果.md)复用主项目的行情数据。默认读取已保存的公告记录，按纽约交易日历重新对齐并校验信号日。原始网页和表格抓取副本保存在本地归档。
- [回归冻结复核](冻结复核/冻结复核结果.md)和[分类跨指数复核](分类跨市场宏观/B组冻结复核/B组跨指数复核结果.md)保留原方案、设置及指数输入。模型文件需在本机生成。分别运行下列两组命令，先训练和冻结，再检验。重新冻结会更新设置中的时间及模型校验值。

~~~powershell
python validate_frozen_regression.py freeze
python validate_frozen_regression.py score
python validate_classification_b.py freeze
python validate_classification_b.py score
~~~

[大模型辅助实验](大模型辅助实验/大模型对比结果.md)保留实验协议、脚本和汇总指标。进入该目录，依次运行 `prepare_experiment.py`、`extract_llm.py`、`evaluate_experiment.py`。第二步依赖本机 `127.0.0.1:11435` 上的 Ollama 服务和 `protocol.json` 指定的模型版本。推理缓存、服务日志及模型文件不随仓库发布。
