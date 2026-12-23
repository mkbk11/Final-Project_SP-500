"""Course materials and data from the same checkout as the dashboard."""
import csv
import json
import re

import streamlit as st

from utils.data_loader import ROOT, REPOSITORY, manifest, source_digest

st.title("S&P 500 短期收益预测")
st.caption("G04 · 数据科学开源工具期末项目　/　1996-11-13 至 2026-11-12")
st.markdown("在交易日收盘后生成信号，预测次日开盘至再下一交易日开盘的收益。"
            "分类任务判断收益是否严格超过 0.2%，回归任务估计收益率。")

st.subheader("课程材料")
files = [
    ("研究报告", "submit/report_SP500_G04.pdf", "application/pdf"),
    ("演示文稿", "submit/PPT_SP500_G04.pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
    ("学术海报", "submit/poster_SP500_G04.pdf", "application/pdf"),
    ("课程提交包", "G04_SP500.zip", "application/zip"),
]
for i, (title, name, mime) in enumerate(files):
    path = ROOT / name
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.markdown(f"**{title}**  \n[{path.name}]({REPOSITORY}/blob/main/{name})")
    if path.is_file():
        right.download_button(f"下载{title} · {path.stat().st_size / 1048576:.2f} MB",
                              path.read_bytes(), file_name=path.name, mime=mime,
                              key=f"course_{i}", on_click="ignore", width="stretch")
    else:
        right.warning("本地副本缺失，请从左侧仓库链接查看。")

readme = (ROOT / "README.md").read_text(encoding="utf-8-sig")
def repo_links(text):
    return re.sub(r"\]\(((?:output|experiments|notebooks|submit)/[^)]*)\)",
                  lambda m: f"]({REPOSITORY}/{'tree' if m[1].endswith('/') else 'blob'}/main/{m[1]})", text)

st.markdown(f"[项目说明与复现步骤]({REPOSITORY}#readme) · [9 份 Notebook]({REPOSITORY}/tree/main/notebooks)")
with st.expander("项目成员与分工"):
    team = readme.partition("## 运行")[0]
    st.markdown("\n".join(line for line in team.splitlines() if line.startswith("|")))
with st.expander("课程包运行方法"):
    st.markdown("解压后在含有 pyproject.toml 和 main.py 的目录中执行以下命令。首次运行需要联网安装依赖。")
    st.code("uv sync\nuv run main.py", language="bash")
    st.download_button("下载 README.md", (ROOT / "README.md").read_bytes(),
                       "README.md", "text/markdown", on_click="ignore")

st.divider()
st.subheader("实验结果")
main, extra, catalog = st.tabs(["主要结果", "补充实验", "数据与图表"])
with main:
    results = readme.partition("## 预期结果")[2].partition("## 补充实验")[0]
    st.markdown(repo_links(results) or f"[查看研究结果]({REPOSITORY})")
with extra:
    rel = "experiments/ablation/summary.csv"
    checks = json.loads((ROOT / "experiments/manifest.json").read_text(encoding="utf-8"))
    if source_digest(ROOT / rel) == checks[rel]:
        with (ROOT / rel).open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        st.caption(f"共 {len(rows)} 项补充实验。各行只比较同一实验中的方案。")
        st.table([{k: v for k, v in row.items() if k not in ("阶段", "来源")} for row in rows])
        st.download_button("下载补充实验汇总", (ROOT / rel).read_bytes(), "summary.csv", "text/csv", on_click="ignore")
    else:
        st.error("补充实验汇总未通过完整性校验。")
with catalog:
    snapshot = manifest()
    assets = snapshot["assets"]
    st.caption(f"共 {len(assets)} 项已校验的网页数据与图表。选择文件后可下载原件。")
    key = st.selectbox("选择数据或图表", list(assets), format_func=lambda k: assets[k]["path"])
    item = assets[key]
    source = ROOT / item["path"]
    st.download_button("下载所选文件", source.read_bytes(), file_name=source.name, on_click="ignore")
    st.markdown(f"[查看仓库中的原文件]({REPOSITORY}/blob/{snapshot['source_commit']}/{item['path']})")
    if source.suffix.lower() == ".png":
        st.image(str(source))
