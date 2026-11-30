# SP500 Lab 启动说明

这是可编辑的 Python 源码包，包含三个网页、原项目固定版本的数据与实验结果、测试、依赖和运行说明。

## 启动

请使用 Python 3.12。进入解压后的 SP500_Lab 文件夹。

macOS / Linux：

```bash
python3.12 -m venv .venv-web
source .venv-web/bin/activate
python -m pip install -r web/requirements.txt
cd web
python -m streamlit run app.py
```

Windows PowerShell：

```powershell
py -3.12 -m venv .venv-web
.\.venv-web\Scripts\python.exe -m pip install -r web\requirements.txt
cd web
..\.venv-web\Scripts\python.exe -m streamlit run app.py
```

然后在浏览器打开 http://localhost:8501 。只安装 web/requirements.txt，不要运行原项目训练入口 run_sp500.py。

## 当前可用范围

- 量化交易页：买入持有支持资金、日期、手续费调整及完整资金曲线、回撤、成交记录和指标；模型历史成绩、手续费敏感性与 DDQN 种子结果可以交互查看。
- 可信 AI 页：时序／随机划分、跨界标签与时间审计、已有泄漏对照、特征 A/B 比较、市场状态汇总。
- 研究成果页：九个研究章节，包含真实结果、交互图表、方法解释与来源。

原仓库没有提交逐日模型预测和持仓明细，因此模型任意参数回测、分类阈值滑块和逐日状态图需要补入原实验文件。相应功能已实现导入接口，并明确显示数据缺失原因，不含虚构预测。

完整说明及导入命令见 web/README.md；检查记录见 web/VALIDATION.md。无需重新训练模型。

## 保存与部署

不涉及真实交易，不需要数据库、登录或付费 API。未推送远端或发布网站。
部署到 Streamlit Community Cloud 时入口为 web/app.py，选择 Python 3.12；部署步骤见 web/README.md。
