"""Look and feel of the dashboard: colours, CSS, small reusable cards and chart style."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

TEAL, CORAL, SAND, LAVENDER, SKY, MINT = "#2EC4B6", "#FF6B6B", "#FFD166", "#9D8DF1", "#4CC9F0", "#80ED99"
INK, PANEL, MUTED = "#0B1D26", "#12303D", "#8FB3B8"
PALETTE = [TEAL, SAND, CORAL, LAVENDER, SKY, MINT, "#F78C6B", "#C7F9CC"]
MODE_COLORS = {"Couples": CORAL, "Family": SAND, "Friends": TEAL, "Solo": LAVENDER, "Business": SKY}
SCALE = [[0, "#12303D"], [0.5, "#1E8A8A"], [1, "#FFD166"]]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
.block-container { padding-top: 1.2rem; max-width: 1300px; }
#MainMenu, footer { visibility: hidden; }
.hero { background: linear-gradient(120deg, #0F3D4A 0%, #1E8A8A 55%, #FFD166 130%); border-radius: 22px;
        padding: 28px 34px; margin-bottom: 18px; position: relative; overflow: hidden; }
.hero h1 { margin: 0; font-size: 2.1rem; color: #fff; letter-spacing: .3px; }
.hero p { margin: 6px 0 0; color: #E3F6F5; font-size: 1rem; }
.hero .badge { display: inline-block; background: rgba(255,255,255,.18); border-radius: 999px; padding: 3px 12px;
               font-size: .75rem; margin-right: 8px; margin-top: 12px; color: #fff; }
.kpi { background: #12303D; border: 1px solid #1d4a5a; border-radius: 16px; padding: 14px 16px; height: 100%;
       border-left: 5px solid var(--c, #2EC4B6); }
.kpi .label { font-size: .72rem; color: #8FB3B8; text-transform: uppercase; letter-spacing: 1px; }
.kpi .value { font-size: 1.65rem; font-weight: 700; color: #fff; line-height: 1.25; }
.kpi .note { font-size: .74rem; color: #8FB3B8; }
.sec { display: flex; align-items: center; gap: 10px; margin: 26px 0 6px; }
.sec .bar { width: 6px; height: 26px; border-radius: 4px; background: linear-gradient(#2EC4B6, #FFD166); }
.sec h3 { margin: 0; font-size: 1.15rem; color: #fff; }
.sec-sub { color: #8FB3B8; font-size: .85rem; margin: 0 0 8px 16px; }
.card { background: #12303D; border: 1px solid #1d4a5a; border-radius: 16px; padding: 16px 18px; height: 100%; }
.card h4 { margin: 0 0 6px; color: #fff; font-size: 1rem; }
.card p { margin: 0; color: #CFE3E4; font-size: .88rem; line-height: 1.5; }
.tag { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .7rem; font-weight: 600; margin-bottom: 8px; }
.insight { background: #0F2A35; border-left: 4px solid #FFD166; border-radius: 10px; padding: 10px 14px; margin: 6px 0;
           color: #E6F2F2; font-size: .9rem; }
.rec { background: #12303D; border: 1px solid #1d4a5a; border-radius: 14px; padding: 12px 16px; margin-bottom: 10px; }
.rec b { color: #FFD166; }
.rec small { color: #8FB3B8; }
div[data-testid="stTabs"] button { font-weight: 600; font-size: .95rem; }
section[data-testid="stSidebar"] { background: #0F2530; border-right: 1px solid #1d4a5a; }
</style>
"""


def setup():
    st.markdown(CSS, unsafe_allow_html=True)
    pio.templates["atlas"] = go.layout.Template(layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=PALETTE,
        font=dict(family="Poppins, sans-serif", color="#EAF4F4", size=12),
        xaxis=dict(gridcolor="#1d4a5a", zerolinecolor="#1d4a5a"), yaxis=dict(gridcolor="#1d4a5a", zerolinecolor="#1d4a5a"),
        margin=dict(l=10, r=10, t=40, b=10), legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#0B1D26", font_size=12)))
    pio.templates.default = "atlas"


def hero(title, subtitle, badges):
    chips = "".join(f'<span class="badge">{b}</span>' for b in badges)
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>{chips}</div>', unsafe_allow_html=True)


def kpi(col, label, value, note="", color=TEAL):
    col.markdown(f'<div class="kpi" style="--c:{color}"><div class="label">{label}</div>'
                 f'<div class="value">{value}</div><div class="note">{note}</div></div>', unsafe_allow_html=True)


def section(title, sub=""):
    st.markdown(f'<div class="sec"><div class="bar"></div><h3>{title}</h3></div>'
                + (f'<div class="sec-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


def insight(text):
    st.markdown(f'<div class="insight">{text}</div>', unsafe_allow_html=True)


def card(col, title, body, tag="", color=TEAL):
    tag_html = f'<span class="tag" style="background:{color}33;color:{color}">{tag}</span><br>' if tag else ""
    col.markdown(f'<div class="card">{tag_html}<h4>{title}</h4><p>{body}</p></div>', unsafe_allow_html=True)


def style(fig, height=380, title=None):
    fig.update_layout(height=height, title=dict(text=title, font=dict(size=15)) if title else None)
    return fig
