# 实验文件与复现

## 两套结果如何区分

[网页清单](../web/data/manifest.json)记录课程发布时采用的 56 个文件。[补充清单](../experiments/manifest.json)覆盖补充实验报告、设置、输入和其余保存结果。文本按 LF 换行校验，图像按原始字节校验。网页不读取最新训练目录。

01 和 03 的新图表写入 `output/reruns/`。02 把输入和特征摘要写入 `data/features/feature_build.json`，每次运行生成新的批次编号。03–09 仅在完成后登记各阶段的文件和上游依赖，索引保存在 `output/runs/<run_id>/`。

| 重跑了哪一章 | 哪些结果需要更新 |
| --- | --- |
| 01 的清洗数据有变化 | 重跑 02，再按顺序运行需要的章节 |
| 02 | 开始新批次，所有后续结果都要重新生成 |
| 04 或 05 | 06、08、09，未变化的另一组预测可继续使用 |
| 08 | 09 |
| 03、06、07 或 09 | 不影响其他章节的计算 |

一次只在一个工作目录运行一个批次。分阶段启动时，按依赖先后执行。只查看保存的表格无需安装训练库。

## 检查命令

~~~bash
python python/verify_experiments.py
python python/test_integrity.py
python python/verify_experiments.py --runs
python python/verify_experiments.py --compare
~~~

第一条使用标准库检查源码结构、共享单元和固定文件。第二条在临时目录模拟缺失、损坏、上游替换与新批次。后两条需要本机已完成 01–09。`--runs` 检查本轮文件、模型数量及表格行数。`--compare` 还逐项比较分类、回归、泄漏对照、交易和分状态五张表的关键字段，绝对误差容限为 0.000001。

若报错中包含上游阶段编号，先重跑该编号，再执行下游。保留旧记录用于追溯，不要把旧文件改名填入空目录。若 DDQN 数值不同，先核对 PyTorch 版本、CPU 线程数、种子、验证集选择和交易区间。保存的课程结果不随重训覆盖。

## 维护代码

训练和评估逻辑保存在 Notebook，命令行入口直接执行代码单元。文献对照使用单元标签 `literature`。保留每份 Notebook 所需的通用工具，便于在没有项目 Python 模块的环境中逐章运行。

- 通用文件校验逻辑以 [experiment_io.py](../python/experiment_io.py) 为准。
- 04 与 05 共用训练辅助单元，08 与 09 共用预测读取单元。各组首份 Notebook 是编辑源。
- 更新公共逻辑后运行 `python python/sync_notebooks.py`，再执行 `python python/sync_notebooks.py --check`。普通训练不需要同步操作。

从旧版迁移时，将单独执行编号脚本的命令改成 `python run_sp500.py --stages 05` 等形式。MLP 已纳入 05，原先的 `mlp_latest.json` 等指针不再参与计算。

[返回首页](../README.md)
