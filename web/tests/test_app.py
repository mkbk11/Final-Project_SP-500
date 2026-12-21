from pathlib import Path

from streamlit.testing.v1 import AppTest
from utils.zh import zh
from utils.data_loader import source_digest

WEB = Path(__file__).resolve().parents[1]


def test_snapshot_hash_handles_windows_line_endings_but_detects_changes(tmp_path):
    source = tmp_path / "result.csv"
    source.write_bytes(b"metric,value\nauc,0.5576\n")
    expected = source_digest(source)
    source.write_bytes(b"metric,value\r\nauc,0.5576\r\n")
    assert source_digest(source) == expected
    source.write_bytes(b"metric,value\r\nauc,0.5577\r\n")
    assert source_digest(source) != expected


def assert_clean(at):
    assert not at.exception, [x.message for x in at.exception]
    assert not at.error, [x.value for x in at.error]


def test_three_pages_and_research_chapters():
    at = AppTest.from_file(str(WEB / "app.py"), default_timeout=60).run()
    assert_clean(at)
    assert any("量化交易" in x.value for x in at.markdown)
    assert len(at.get("plotly_chart")) >= 4
    # Streamlit 1.50 AppTest.switch_page hashes file names rather than custom
    # url_path values. Test each page directly; browser QA covers navigation.
    at = AppTest.from_file(str(WEB / "pages/trustworthy_ai.py"), default_timeout=60).run()
    assert_clean(at)
    assert at.radio[0].label == "数据划分方式"
    assert len(at.tabs) == 4
    at.radio[0].set_value("Random assignment").run()
    assert_clean(at)
    at.selectbox[0].set_value(51).run()
    assert_clean(at)
    next(x for x in at.radio if x.label == zh("Saved evidence")).set_value("Random vs. chronological split").run()
    assert_clean(at)
    at.selectbox(key="leak_task").set_value("Regression").run()
    assert_clean(at)
    next(x for x in at.selectbox if x.label == zh("Market state")).set_value("Bear").run()
    assert_clean(at)
    at = AppTest.from_file(str(WEB / "pages/research_results.py"), default_timeout=60).run()
    assert_clean(at)
    chapters = at.selectbox(key="research_chapter").options
    for chapter in chapters:
        at.selectbox(key="research_chapter").set_value(chapter).run()
        assert_clean(at)
        if chapter.startswith("06"):
            assert any("补充实验" in item.label for item in at.expander)
            assert any("本地语言模型" in item.value for item in at.markdown)
        if chapter.startswith("02"):
            next(x for x in at.radio if x.label == zh("Feature family")).set_value("Cross-market").run()
            assert_clean(at)
        if chapter.startswith("03"):
            for option in ["Target correlations", "Yearly behavior", "Return tails & dependence"]:
                next(x for x in at.radio if x.label == zh("Explore")).set_value(option).run()
                assert_clean(at)


def test_submit_capital_and_fee_update_results():
    at = AppTest.from_file(str(WEB / "app.py"), default_timeout=60).run()
    assert_clean(at)
    first = at.session_state["bt_result"][1]["Buy & Hold"]["metrics"]
    at.number_input[0].set_value(20000.0)
    button = next(x for x in at.button if x.label == zh("Run Backtest"))
    button.click().run()
    assert_clean(at)
    second = at.session_state["bt_result"][1]["Buy & Hold"]["metrics"]
    assert abs(second["Final Portfolio Value"] - 2 * first["Final Portfolio Value"]) < 1e-7
    next(x for x in at.radio if x.label == zh("Test cohort")).set_value("Classification · 449 sessions").run()
    assert_clean(at)
    next(x for x in at.selectbox if x.label == zh("Saved single-side cost (bps)")).set_value(20).run()
    assert_clean(at)


def test_optional_predictions_enable_controls_and_share_dates(monkeypatch):
    # In-memory UI fixtures only; never registered or shipped as model outputs.
    from utils import data_loader as dl
    fixture = dl.test_intervals("classification").assign(prediction=.5)
    monkeypatch.setattr(dl, "available_predictions", lambda: ({"class_a": fixture}, {}))
    at = AppTest.from_file(str(WEB / "pages/trading_simulator.py"), default_timeout=60).run()
    at.multiselect(key="strategies").set_value(["buy_hold", "class_a"]).run()
    assert_clean(at)
    next(x for x in at.button if x.label == zh("Run Backtest")).click().run()
    assert_clean(at)
    results = at.session_state["bt_result"][1]
    assert len(results) == 2
    assert all(len(r["history"]) == 449 for r in results.values())
    at = AppTest.from_file(str(WEB / "pages/trustworthy_ai.py"), default_timeout=60).run()
    assert_clean(at)
    at.slider(key="threshold_class_a").set_value(.8).run()
    assert_clean(at)
    at.slider(key="threshold_class_a").set_value(.2).run()
    assert_clean(at)


def test_ddqn_replay_rejects_arbitrary_new_start(monkeypatch):
    from utils import data_loader as dl
    from datetime import date
    fixture = dl.test_intervals().assign(prediction=0)
    monkeypatch.setattr(dl, "available_predictions", lambda: ({"ddqn": fixture}, {}))
    at = AppTest.from_file(str(WEB / "pages/trading_simulator.py"), default_timeout=60).run()
    at.multiselect(key="strategies").set_value(["buy_hold", "ddqn"]).run()
    next(x for x in at.button if x.label == zh("Run Backtest")).click().run()
    assert_clean(at)
    at.date_input(key="entry_date").set_value(date(2025, 1, 1))
    next(x for x in at.button if x.label == zh("Run Backtest")).click().run()
    assert not at.exception
    expected = zh("Saved DDQN replay requires its full 752-session original window. "
                  "Remove DDQN to compare shorter windows.")
    assert any(expected in error.value for error in at.error)
