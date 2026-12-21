# 结果与复现

网页按 [manifest.json](../web/data/manifest.json) 读取课程结果。文件名中的时间戳是实验批次标识，改名或替换表格会使网页校验失败。可在网页环境执行以下命令核对固定输入。

~~~powershell
python web/scripts/export_web_assets.py --verify
~~~

| 来源 | 网页所用目录 | 本地重新运行 |
| --- | --- | --- |
| 01、03 图表与统计 | output/preprocessing、output/feature_analysis | output/reruns 下的同名目录 |
| 02 特征与划分 | 网页从原始输入重建 | data/features、data/model_splits，含供 04、05 校验的 feature_build.json |
| 04、05、06 模型汇总 | output/final_comparison | 训练与对照各自新建时间戳目录 |
| 07 可信评估 | output/validation_experiments | 新建时间戳目录 |
| 尾部分析、MLP、交易和市场状态 | output/fusion 下的指定批次 | 新建时间戳目录，用本机生成的 latest 文件连接各阶段 |

仓库只发布精选表格和图形。完整训练模型、逐日预测、缓存、虚拟环境及历史运行日志留在本机。首次复现请从根目录运行 python run_sp500.py，单独执行后续阶段前需先生成相应输入。只查看网页时无需训练。

[返回项目首页](../README.md)
