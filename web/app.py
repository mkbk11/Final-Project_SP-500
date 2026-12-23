"""SP500 Lab entrypoint. Run: python -m streamlit run web/app.py"""
from pathlib import Path
import sys


WEB = Path(__file__).resolve().parent
if str(WEB) not in sys.path:
    sys.path.insert(0, str(WEB))

from utils.zh import st
from utils.data_loader import asset_integrity, manifest

st.set_page_config(page_title="标普 500 研究实验室", page_icon="📈", layout="wide", initial_sidebar_state="auto")
st.markdown(f"<style>{(WEB / 'assets/styles.css').read_text()}</style>", unsafe_allow_html=True)
st.logo((WEB / "assets/logo.svg").read_text(encoding="utf-8"), size="large")

pg = st.navigation([
    st.Page("pages/trading_simulator.py", title="交易模拟", icon=":material/candlestick_chart:", default=True, url_path="trading"),
    st.Page("pages/trustworthy_ai.py", title="可信 AI 实验室", icon=":material/science:", url_path="trustworthy-ai"),
    st.Page("pages/research_results.py", title="研究结果", icon=":material/auto_stories:", url_path="research"),
    st.Page("pages/course.py", title="项目与下载", icon=":material/folder_open:", url_path="course"),
])
with st.sidebar:
    st.caption("研究数据快照")
    st.markdown("**7,547 个交易日**  \n1996-11-13 至 2026-11-12")
    st.markdown("9 份 Notebook · 9 项补充实验  \n持有或空仓 · 历史模拟")
    st.caption("仅供研究与课程展示，不提供实时交易或模型训练。")
    with st.expander("数据来源"):
        st.caption(f"来源提交：{manifest()['source_commit'][:7]}\n\n结果保存时间：{manifest()['results_saved']}")
        st.link_button("查看源码仓库", "https://github.com/mkbk11/Final-Project_SP-500")
try:
    failures = asset_integrity()
    if failures:
        st.error("源数据未通过快照完整性校验：" + ", ".join(failures))
        st.stop()
    pg.run()
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.info("请将 web/ 与 data/、output/ 放在同一项目根目录。安装与数据校验说明见 web/README.md。")
