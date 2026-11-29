"""SP500 Lab entrypoint. Run: python -m streamlit run web/app.py"""
from pathlib import Path
import sys

import streamlit as st

WEB = Path(__file__).resolve().parent
if str(WEB) not in sys.path:
    sys.path.insert(0, str(WEB))

from utils.data_loader import asset_integrity, manifest

st.set_page_config(page_title="SP500 Lab · Financial AI", page_icon="📈", layout="wide", initial_sidebar_state="auto")
st.markdown(f"<style>{(WEB / 'assets/styles.css').read_text()}</style>", unsafe_allow_html=True)
st.logo(str(WEB / "assets/logo.svg"), size="large")

pg = st.navigation([
    st.Page("pages/trading_simulator.py", title="Trading Simulator", icon=":material/candlestick_chart:", default=True, url_path="trading"),
    st.Page("pages/trustworthy_ai.py", title="Trustworthy AI Lab", icon=":material/science:", url_path="trustworthy-ai"),
    st.Page("pages/research_results.py", title="Research Results", icon=":material/auto_stories:", url_path="research"),
])
with st.sidebar:
    st.caption("RESEARCH SNAPSHOT")
    st.markdown("**7,547 market sessions**  \n1996-11-13 → 2026-11-12")
    st.markdown("9 notebooks · Saved experiments  \nLong / cash · Historical simulation")
    st.caption("Research and classroom use. No live trading or model training.")
    with st.expander("Data provenance"):
        st.caption(f"Source: {manifest()['source_commit'][:7]}\n\nResults saved: {manifest()['results_saved']}")
        st.link_button("Open source repository", "https://github.com/mkbk11/Final-Project_SP-500")
try:
    failures = asset_integrity()
    if failures:
        st.error("Source data failed the snapshot integrity check: " + ", ".join(failures))
        st.stop()
    pg.run()
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.info("Keep web/ beside the bundled data/ and output/ folders. See web/README.md for setup and artifact validation.")
