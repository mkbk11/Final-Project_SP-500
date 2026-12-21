# 补充实验

这些实验使用独立的时间窗口、验证规则和模型配置。请把结果与主流程的单次留出测试分开解读。以下命令从仓库根目录运行，建议在独立工作副本中复跑，部分脚本会更新同目录下的历史报告和设置。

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
