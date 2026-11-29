"""Shared presentation components, units, and Plotly conventions."""
from html import escape

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from utils.zh import st, zh

NAVY, BLUE, TEAL, RED = "#132D50", "#3569B7", "#16836D", "#C65359"
PALETTE = [NAVY, BLUE, TEAL, "#8772AF", "#D59A38", "#6C899B"]
STATE_COLORS = {"Bear": RED, "Sideways": "#C38B33", "Bull": TEAL}
SPLIT_COLORS = {"Train": NAVY, "Validation": "#759DD2", "Test": TEAL, "Removed boundary": RED}


def style(fig, height=370, y_title=None):
    fig.update_layout(template="plotly_white", height=height, colorway=PALETTE,
                      font=dict(family="Arial, sans-serif", size=13, color="#34445C"),
                      margin=dict(l=20, r=20, t=35, b=40), paper_bgcolor="white", plot_bgcolor="white",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
                      hoverlabel=dict(bgcolor="white"), hovermode="x unified")
    fig.update_xaxes(showgrid=False, zeroline=False, title=None)
    fig.update_yaxes(gridcolor="#EDF1F6", zerolinecolor="#D8E0EB", title=y_title)
    return fig


def chart(fig, key=None):
    st.plotly_chart(fig, use_container_width=True, key=key,
                    config={"displaylogo": False, "scrollZoom": False,
                            "toImageButtonOptions": {"format": "png", "scale": 2}})


def header(kicker, title, description):
    st.markdown(f'<div class="eyebrow">{escape(zh(kicker))}</div><h1>{escape(zh(title))}</h1>'
                f'<p class="page-intro">{escape(zh(description))}</p>', unsafe_allow_html=True)


def section(title, description=None):
    st.markdown(f'<h3 class="section-title">{escape(zh(title))}</h3>', unsafe_allow_html=True)
    if description:
        st.caption(description)


def insight(title, body):
    st.markdown(f'<div class="insight"><strong>{escape(zh(title))}</strong><p>{escape(zh(body))}</p></div>', unsafe_allow_html=True)


def kpis(items):
    """items: (label, formatted value, supporting text[, tone])."""
    cards = []
    for item in items:
        label, value, note = item[:3]
        tone = item[3] if len(item) > 3 else "neutral"
        cards.append(f'<div class="kpi"><div class="kpi-label">{escape(zh(label))}</div>'
                     f'<div class="kpi-value {tone}">{escape(str(value))}</div>'
                     f'<div class="kpi-note">{escape(zh(note))}</div></div>')
    st.markdown('<div class="kpi-grid">' + ''.join(cards) + '</div>', unsafe_allow_html=True)


def fmt(value, kind="number"):
    if value is None or not np.isfinite(value):
        return "不适用"
    if kind == "pct": return f"{value:.2%}"
    if kind == "money": return f"${value:,.2f}"
    if kind == "integer": return f"{value:,.0f}"
    return f"{value:.3f}"


def bar(data, x, y, color=None, percent=False, height=350):
    fig = px.bar(data, x=x, y=y, color=color, barmode="group", color_discrete_sequence=PALETTE)
    labels = {"roc_auc": "ROC-AUC ↑", "ap": "Average precision ↑", "rmse_bp": "RMSE (bps) ↓",
              "mae_bp": "MAE (bps) ↓", "r2": "R² ↑", "f1": "F1-score ↑", "accuracy": "Accuracy ↑",
              "balanced_accuracy": "Balanced accuracy ↑", "direction_accuracy": "Direction accuracy",
              "total_return": "Net total return", "mean": "Mean duration (sessions)",
              "delta_final_minus_baseline": "Difference: B − A", "positive_ratio": "Positive class fraction",
              "return_std": "Return standard deviation", "mean_return": "Mean return"}
    style(fig, height, labels.get(y, y.replace("_", " ")))
    if percent: fig.update_yaxes(tickformat=".0%")
    return fig


def heatmap(matrix, zmin=None, zmax=None, percent=False, height=430):
    fig = go.Figure(go.Heatmap(z=matrix.to_numpy(), x=list(matrix.columns), y=list(matrix.index),
                             colorscale="Blues" if zmin is None or zmin >= 0 else "RdBu_r",
                             zmin=zmin, zmax=zmax, texttemplate="%{z:.0%}" if percent else "%{z:.2f}",
                             hovertemplate="%{y} × %{x}<br>%{z:.4f}<extra></extra>"))
    style(fig, height)
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    return fig


def data_table(frame, height=None):
    st.dataframe(frame, hide_index=True, width="stretch", height=height or "auto")


def download(frame, name, label="Download CSV"):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), name, "text/csv", key=f"download_{name}")
