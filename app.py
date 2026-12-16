"""Tourism Experience Atlas: Streamlit dashboard, model lab and trip planner."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import ui
from src.features import NUM_COLS, CLS_CAT, REG_CAT
from src.recommender import AttractionRecommender  # noqa: F401  (needed to load the saved recommender)

st.set_page_config(page_title="Tourism Experience Atlas", page_icon="🧭", layout="wide")
ui.setup()
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MODES = ["Couples", "Family", "Friends", "Solo", "Business"]


@st.cache_data
def load_data():
    df = pd.read_csv(ROOT / "data" / "tourism_clean.csv", parse_dates=["VisitDate"])
    att = pd.read_csv(ROOT / "data" / "attractions.csv")
    iso = pd.read_csv(ROOT / "data" / "country_iso.csv")
    return df, att, iso


@st.cache_data
def load_results():
    out = {}
    for f in (ROOT / "data" / "results").glob("*"):
        out[f.stem] = json.load(open(f)) if f.suffix == ".json" else pd.read_csv(f)
    return out


@st.cache_resource
def load_models():
    m = ROOT / "models"
    return {k: joblib.load(m / f"{v}.joblib") for k, v in
            {"cls": "visit_mode_model", "reg": "rating_model", "risk": "low_rating_model", "rec": "recommender"}.items()}


df, attractions, iso = load_data()
R = load_results()


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


# ------------------------------------------------------------------ sidebar filters
with st.sidebar:
    st.markdown("## 🧭 Filters")
    st.caption("They change the Overview, Markets, Attractions and Travellers tabs.")
    years = st.slider("Visit years", int(df.VisitYear.min()), int(df.VisitYear.max()), (2013, 2019))
    continents = st.multiselect("Traveller continent", sorted(df.Continent.unique()), default=sorted(df.Continent.unique()))
    modes = st.multiselect("Visit mode", MODES, default=MODES)
    dests = st.multiselect("Destination", sorted(df.Destination.unique()), default=sorted(df.Destination.unique()))
    st.markdown("---")
    st.caption("Data: 52,930 reviews by 33,530 travellers across 30 attractions in Bali, Yogyakarta and Malang, 2013 to 2022. "
               "Years 2020 to 2022 are thin because of the pandemic, so the default view stops at 2019.")

f = df[df.VisitYear.between(*years) & df.Continent.isin(continents) & df.VisitMode.isin(modes) & df.Destination.isin(dests)]
if f.empty:
    st.warning("No data for these filters. Please widen the selection.")
    st.stop()

ui.hero("Tourism Experience Atlas",
        "Where travellers come from, what they love, and where the experience breaks. Built from Indonesia's Bali, Yogyakarta and Malang visit reviews.",
        [f"{len(f):,} visits in view", f"{f.UserId.nunique():,} travellers", f"{f.Country.nunique()} origin countries"])

tabs = st.tabs(["🏝 Overview", "🌍 Markets", "🎡 Attractions", "👨‍👩‍👧 Travellers", "💡 Action Plan", "🤖 Trip Planner", "🧪 Model Lab"])

# ------------------------------------------------------------------ overview
with tabs[0]:
    c = st.columns(7)
    ui.kpi(c[0], "Visits", f"{len(f):,}", "reviews in view", ui.TEAL)
    ui.kpi(c[1], "Travellers", f"{f.UserId.nunique():,}", "unique people", ui.SKY)
    ui.kpi(c[2], "Avg rating", f"{f.Rating.mean():.2f} / 5", "all visits", ui.SAND)
    ui.kpi(c[3], "Satisfied", pct(f.Satisfied.mean()), "gave 4 or 5 stars", ui.MINT)
    ui.kpi(c[4], "Disappointed", pct(f.LowRating.mean()), "gave 1 or 2 stars", ui.CORAL)
    ui.kpi(c[5], "Repeat visits", pct((f.VisitNumber > 1).mean()), "not the first review", ui.LAVENDER)
    top3 = f.Country.value_counts(normalize=True).head(3).sum()
    ui.kpi(c[6], "Top 3 markets", pct(top3), "share of all visits", ui.SAND)

    ui.section("How demand moves over time", "Monthly visits with the average rating on top. The long drop after 2016 and the pandemic fall are both visible.")
    m = f.groupby("VisitDate").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).reset_index()
    fig = go.Figure()
    fig.add_bar(x=m.VisitDate, y=m.Visits, name="Visits", marker_color=ui.TEAL, opacity=0.75)
    fig.add_scatter(x=m.VisitDate, y=m.Rating.rolling(6, min_periods=1).mean(), name="Rating (6 month avg)", yaxis="y2", line=dict(color=ui.SAND, width=3))
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[3.5, 5], showgrid=False, title="Rating"), yaxis_title="Visits",
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(ui.style(fig, 360), width="stretch")

    a, b = st.columns([1.2, 1])
    with a:
        ui.section("Seasonality", "Which months are busy, and when ratings dip.")
        s = f.groupby("VisitMonth").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).reindex(range(1, 13))
        fig = go.Figure()
        fig.add_bar(x=MONTHS, y=s.Visits, marker_color=[ui.CORAL if v == s.Visits.max() else ui.TEAL for v in s.Visits], name="Visits")
        fig.add_scatter(x=MONTHS, y=s.Rating, yaxis="y2", name="Rating", line=dict(color=ui.SAND, width=3), mode="lines+markers")
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[3.8, 4.5], showgrid=False), showlegend=False)
        st.plotly_chart(ui.style(fig, 340), width="stretch")
    with b:
        ui.section("Rating mix", "Most reviews are 4 or 5 stars.")
        r = f.Rating.value_counts(normalize=True).sort_index()
        fig = px.bar(x=r.index.astype(str) + " ★", y=r.values, color=r.index.astype(str),
                     color_discrete_sequence=[ui.CORAL, "#F78C6B", ui.SAND, ui.MINT, ui.TEAL], labels={"x": "", "y": "Share of visits"})
        fig.update_layout(showlegend=False, yaxis_tickformat=".0%")
        st.plotly_chart(ui.style(fig, 340), width="stretch")

    ui.section("Year by month heatmap", "The number in each box is the visit count. Darker means fewer visits.")
    h = f.pivot_table(index="VisitYear", columns="VisitMonth", values="Rating", aggfunc="size").reindex(columns=range(1, 13))
    fig = px.imshow(h.values, x=MONTHS, y=h.index.astype(str), text_auto=",d", color_continuous_scale=ui.SCALE, aspect="auto", labels=dict(color="Visits"))
    fig.update_traces(textfont_size=11)
    st.plotly_chart(ui.style(fig, 330), width="stretch")

# ------------------------------------------------------------------ markets
with tabs[1]:
    country = f.groupby("Country").agg(Visits=("Rating", "size"), Rating=("Rating", "mean"), Satisfied=("Satisfied", "mean")).reset_index().merge(iso, on="Country", how="left")
    c = st.columns(4)
    ui.kpi(c[0], "Biggest market", country.sort_values("Visits").iloc[-1].Country, f"{country.Visits.max():,} visits", ui.TEAL)
    ui.kpi(c[1], "Top 5 share", pct(country.nlargest(5, "Visits").Visits.sum() / country.Visits.sum()), "concentration risk", ui.CORAL)
    big = country[country.Visits >= 300]
    ui.kpi(c[2], "Happiest big market", big.sort_values("Rating").iloc[-1].Country, f"{big.Rating.max():.2f} stars (300+ visits)", ui.MINT)
    ui.kpi(c[3], "Domestic share", pct(f.IsDomestic.mean()), "travellers from Indonesia", ui.SAND)

    ui.section("Where travellers come from", "Colour shows the number of visits. Hover to see satisfaction.")
    fig = px.choropleth(country.dropna(subset=["ISO3"]), locations="ISO3", color="Visits", hover_name="Country", hover_data={"ISO3": False, "Rating": ":.2f", "Visits": ":,"},
                        color_continuous_scale=ui.SCALE, range_color=(0, country.Visits.quantile(0.95)))
    fig.update_geos(bgcolor="rgba(0,0,0,0)", showframe=False, showcoastlines=False, landcolor="#10303c", oceancolor="#0B1D26", showocean=True, projection_type="natural earth")
    st.plotly_chart(ui.style(fig, 470), width="stretch")

    a, b = st.columns([1, 1.1])
    with a:
        ui.section("Top markets: volume and happiness", "Bar length is visits. Colour is the average rating.")
        t = country.nlargest(12, "Visits").sort_values("Visits")
        fig = px.bar(t, x="Visits", y="Country", orientation="h", color="Rating", color_continuous_scale=["#FF6B6B", "#FFD166", "#2EC4B6"], range_color=(3.9, 4.3))
        st.plotly_chart(ui.style(fig, 420), width="stretch")
    with b:
        ui.section("Continent to region to country", "Click a block to zoom in.")
        sun = f.groupby(["Continent", "Region", "Country"]).size().reset_index(name="Visits")
        sun = sun[sun.Visits >= 100]
        fig = px.sunburst(sun, path=["Continent", "Region", "Country"], values="Visits", color="Continent", color_discrete_sequence=ui.PALETTE)
        st.plotly_chart(ui.style(fig, 420), width="stretch")

    ui.section("When each continent travels", "Each row adds up to 100%. The number in each box is the share of that continent's visits in the month.")
    p = pd.crosstab(f.Continent, f.VisitMonth, normalize="index").reindex(columns=range(1, 13))
    fig = px.imshow(p.values, x=MONTHS, y=p.index, text_auto=".0%", color_continuous_scale=ui.SCALE, aspect="auto", labels=dict(color="Share"))
    fig.update_traces(textfont_size=11)
    st.plotly_chart(ui.style(fig, 300), width="stretch")

# ------------------------------------------------------------------ attractions
with tabs[2]:
    at = f.groupby(["Attraction", "AttractionType", "Destination"]).agg(Visits=("Rating", "size"), Rating=("Rating", "mean"), Disappointed=("LowRating", "mean")).reset_index()
    at = at[at.Visits >= 20]
    avg_r = f.Rating.mean()
    c = st.columns(4)
    star = at[at.Visits >= 500].sort_values("Rating").iloc[-1]
    weak = at[at.Visits >= 500].sort_values("Rating").iloc[0]
    ui.kpi(c[0], "Most visited", at.sort_values("Visits").iloc[-1].Attraction, f"{at.Visits.max():,} visits", ui.TEAL)
    ui.kpi(c[1], "Best loved (500+ visits)", star.Attraction, f"{star.Rating:.2f} stars", ui.MINT)
    ui.kpi(c[2], "Weakest (500+ visits)", weak.Attraction, f"{weak.Rating:.2f} stars, {pct(weak.Disappointed, 0)} disappointed", ui.CORAL)
    ui.kpi(c[3], "Attractions in view", f"{len(at)}", "with 20+ visits", ui.SAND)

    ui.section("Stars, hidden gems and problem spots", "Right of centre means popular. Above the line means loved. Bottom right needs attention first.")
    fig = px.scatter(at, x="Visits", y="Rating", size="Visits", color="Destination", hover_name="Attraction", log_x=True, size_max=48,
                     color_discrete_map={"Bali": ui.TEAL, "Yogyakarta": ui.SAND, "Malang": ui.CORAL}, hover_data={"AttractionType": True, "Disappointed": ":.1%"})
    fig.add_hline(y=avg_r, line_dash="dot", line_color=ui.MUTED, annotation_text="average rating", annotation_font_color=ui.MUTED)
    fig.add_vline(x=1000, line_dash="dot", line_color=ui.MUTED)
    for x, y, t in [(0.97, 0.97, "STARS"), (0.03, 0.97, "HIDDEN GEMS"), (0.97, 0.03, "NEEDS FIXING"), (0.03, 0.03, "WATCH")]:
        fig.add_annotation(xref="paper", yref="paper", x=x, y=y, text=t, showarrow=False, font=dict(color=ui.MUTED, size=11),
                           xanchor="right" if x > 0.5 else "left", yanchor="top" if y > 0.5 else "bottom")
    st.plotly_chart(ui.style(fig, 500), width="stretch")

    a, b = st.columns([1.3, 1])
    with a:
        ui.section("Attraction leaderboard")
        st.dataframe(at.sort_values("Visits", ascending=False)[["Attraction", "Destination", "AttractionType", "Visits", "Rating", "Disappointed"]],
                     hide_index=True, width="stretch", height=420,
                     column_config={"Visits": st.column_config.ProgressColumn("Visits", max_value=int(at.Visits.max()), format="%d"),
                                    "Rating": st.column_config.NumberColumn("Rating", format="%.2f ★"),
                                    "Disappointed": st.column_config.NumberColumn("1-2★ share", format="%.1f%%", help="Share of visitors who gave 1 or 2 stars")})
    with b:
        ui.section("Attraction types", "Average rating by type (types with 100+ visits).")
        ty = f.groupby("AttractionType").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).reset_index()
        ty = ty[ty.Visits >= 100].sort_values("Rating")
        fig = px.bar(ty, x="Rating", y="AttractionType", orientation="h", color="Rating", color_continuous_scale=["#FF6B6B", "#FFD166", "#2EC4B6"], range_color=(3.5, 4.7), text=ty.Rating.round(2))
        fig.update_layout(xaxis_range=[3, 5], coloraxis_showscale=False)
        st.plotly_chart(ui.style(fig, 420), width="stretch")

    ui.section("Attraction deep dive", "Pick one place to see who visits and how happy they are over time.")
    pick = st.selectbox("Attraction", at.sort_values("Visits", ascending=False).Attraction, label_visibility="collapsed")
    g = f[f.Attraction == pick]
    a, b, c3 = st.columns(3)
    mm = g.VisitMode.value_counts(normalize=True)
    fig = px.pie(values=mm.values, names=mm.index, hole=0.6, color=mm.index, color_discrete_map=ui.MODE_COLORS, title="Visit mode mix")
    a.plotly_chart(ui.style(fig, 300), width="stretch")
    co = g.Country.value_counts().head(8).sort_values()
    fig = px.bar(x=co.values, y=co.index, orientation="h", title="Top origin countries", color_discrete_sequence=[ui.TEAL])
    b.plotly_chart(ui.style(fig, 300), width="stretch")
    yr = g.groupby("VisitYear").agg(Rating=("Rating", "mean"), n=("Rating", "size")).query("n >= 10").reset_index()
    fig = px.line(yr, x="VisitYear", y="Rating", markers=True, title="Average rating by year", color_discrete_sequence=[ui.SAND])
    fig.update_yaxes(range=[3, 5])
    c3.plotly_chart(ui.style(fig, 300), width="stretch")

# ------------------------------------------------------------------ travellers
with tabs[3]:
    mix = f.VisitMode.value_counts(normalize=True).reindex(MODES).fillna(0)
    c = st.columns(5)
    for col, mode in zip(c, MODES):
        ui.kpi(col, mode, pct(mix[mode]), f"{f[f.VisitMode == mode].Rating.mean():.2f} stars" if mix[mode] else "no data", ui.MODE_COLORS[mode])

    a, b = st.columns(2)
    with a:
        ui.section("Visit mode mix over the years", "Family share dipped until 2018 and jumped back in 2019.")
        y = pd.crosstab(f.VisitYear, f.VisitMode, normalize="index").reindex(columns=MODES).fillna(0)
        y = y[y.index <= 2019]
        fig = px.area(y, color_discrete_map=ui.MODE_COLORS, labels={"value": "Share", "VisitYear": "Year"})
        fig.update_layout(yaxis_tickformat=".0%", legend_title="")
        st.plotly_chart(ui.style(fig, 360), width="stretch")
    with b:
        ui.section("Who travels how, by continent", "Each row adds up to 100%.")
        p = pd.crosstab(f.Continent, f.VisitMode, normalize="index").reindex(columns=MODES).fillna(0)
        fig = px.imshow(p.values, x=MODES, y=p.index, text_auto=".0%", color_continuous_scale=ui.SCALE, aspect="auto")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(ui.style(fig, 360), width="stretch")

    ui.section("Which attraction types each group prefers", "Each row is an attraction type. Bright cells show the dominant travel group for that type.")
    p = pd.crosstab(f.AttractionType, f.VisitMode, normalize="index").reindex(columns=MODES).fillna(0)
    p = p.loc[f.AttractionType.value_counts().index[:14]]
    fig = px.imshow(p.values, x=MODES, y=p.index, text_auto=".0%", color_continuous_scale=ui.SCALE, aspect="auto")
    fig.update_layout(coloraxis_showscale=False)
    st.plotly_chart(ui.style(fig, 470), width="stretch")

    if "country_segments" in R:
        ui.section("Market segments", "Countries grouped by how their travellers behave (K-Means on visit mode mix, rating and attraction taste).")
        seg = R["country_segments"]
        fig = px.scatter(seg, x="Family", y="Couples", size="Visits", color="SegmentName", hover_name="Country", text="Country",
                         hover_data={"AvgRating": ":.2f", "Visits": ":,"}, size_max=45, color_discrete_sequence=ui.PALETTE)
        fig.update_traces(textposition="top center", textfont_size=10)
        fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%", legend_title="")
        st.plotly_chart(ui.style(fig, 470), width="stretch")
        summary = seg.groupby("SegmentName").agg(Countries=("Country", lambda s: ", ".join(s.head(6)) + ("..." if len(s) > 6 else "")),
                                                 Visits=("Visits", "sum"), AvgRating=("AvgRating", "mean"), Couples=("Couples", "mean"), Family=("Family", "mean"),
                                                 Friends=("Friends", "mean")).reset_index().round(2)
        st.dataframe(summary, hide_index=True, width="stretch")

# ------------------------------------------------------------------ action plan
with tabs[4]:
    st.caption("This tab always uses the full data set, so the advice does not change with the sidebar filters.")
    d = df
    overall = d.Rating.mean()
    at_all = d.groupby("Attraction").agg(Visits=("Rating", "size"), Rating=("Rating", "mean"), Low=("LowRating", "mean"))
    kuta = at_all.loc["Kuta Beach - Bali"]
    palace = at_all.loc["Yogyakarta Palace"]
    bali_med = d[(d.Destination == "Bali")].groupby("Attraction").Rating.mean().median()
    gain = kuta.Visits / len(d) * (bali_med - kuta.Rating)
    dest = d.groupby("Destination").agg(V=("Rating", "size"), R=("Rating", "mean"))
    cty = d.Country.value_counts(normalize=True)
    cr = d.groupby("Country").Rating.mean()
    mode_c = pd.crosstab(d.Country, d.VisitMode, normalize="index")
    peak = d.VisitYear.value_counts()
    month = d.groupby("VisitMonth").size()
    wp = d[d.AttractionType == "Water Parks"]
    domestic = d[d.IsDomestic == 1]

    ui.section("What the data says in one minute")
    k = st.columns(3)
    ui.card(k[0], "The business is concentrated", f"Bali gets {pct(dest.loc['Bali', 'V'] / dest.V.sum(), 0)} of all visits and Australia, the UK and the US bring {pct(cty.head(3).sum(), 0)} of visitors. One bad season in one of these places hurts a lot.", "RISK", ui.CORAL)
    ui.card(k[1], "Quality is high, but uneven", f"{pct(d.Satisfied.mean(), 0)} of visits get 4 or 5 stars. The trouble is local: Kuta Beach averages {kuta.Rating:.2f} and {pct(kuta.Low, 0)} of its visitors leave disappointed.", "FINDING", ui.SAND)
    ui.card(k[2], "Small places win hearts", f"Malang has only {pct(dest.loc['Malang', 'V'] / dest.V.sum(), 1)} of visits yet the best average rating ({dest.loc['Malang', 'R']:.2f}). It is under-promoted.", "OPPORTUNITY", ui.MINT)

    ui.section("Recommended actions, in priority order")
    recs = [
        ("1. Fix Kuta Beach first", f"Kuta has {int(kuta.Visits):,} visits, an average of {kuta.Rating:.2f} and {pct(kuta.Low, 0)} one or two star reviews. Seminyak Beach also scores low. Raising Kuta to the Bali median ({bali_med:.2f}) would lift the whole business average by about {gain:.2f} stars.",
         "Work with the local tourism office on cleanliness, crowd control and set expectations on the booking page (best hours, what to expect).", "Kuta average rating, share of 1-2 star reviews"),
        ("2. Promote Malang and its nature sites", f"Malang is the highest rated destination ({dest.loc['Malang', 'R']:.2f}) but only {int(dest.loc['Malang', 'V']):,} visits. Bromo Tengger Semeru and Mount Semeru score above 4.6.",
         "Add Malang add-ons to Bali and Yogyakarta packages. Target friends and nature groups, which are its biggest visitor types.", "Malang share of visits, package sales"),
        ("3. Build family bundles for Australia", f"Australia sends {pct(cty['Australia'], 0)} of visitors and {pct(mode_c.loc['Australia', 'Family'], 0)} of them travel as a family. Water parks are {pct((wp.VisitMode == 'Family').mean(), 0)} family visits and rate {wp.Rating.mean():.2f}.",
         "Create family packages around Waterbom Bali, Monkey Forest and Tegalalang, with kid friendly timing and transport.", "Family share, bookings per family package"),
        ("4. Sell romance to the UK, Canada and Europe", f"The UK is {pct(mode_c.loc['United Kingdom', 'Couples'], 0)} couples, Canada {pct(mode_c.loc['Canada', 'Couples'], 0)}, Netherlands {pct(mode_c.loc['Netherlands', 'Couples'], 0)}.",
         "Offer sunset, temple and spa itineraries for couples in these markets. Keep family promotions for Australia.", "Couples conversion by market"),
        ("5. Spread the market risk", f"The top 3 origin countries bring {pct(cty.head(3).sum(), 0)} of visits. India is {pct(cty['India'], 1)} of visits and rates {cr['India']:.2f}, Indonesians are only {pct(cty['Indonesia'], 1)} but rate {cr['Indonesia']:.2f}. Singapore is {pct(cty['Singapore'], 1)} of visits and rates only {cr['Singapore']:.2f}, below the {overall:.2f} average.",
         "Grow India and domestic travel, where satisfaction is above average. Find out why Singapore visitors are less happy before pushing more volume there. Track the top 3 share every quarter.", "Top 3 share, domestic share, Singapore rating"),
        ("6. Fill the quiet months", f"{MONTHS[int(month.idxmin()) - 1]} is the quietest month ({int(month.min()):,} visits) and {MONTHS[int(month.idxmax()) - 1]} the busiest ({int(month.max()):,}), a gap of {pct(1 - month.min() / month.max(), 0)}.",
         "Use discounts in quiet months and early booking offers for the August to October European peak.", "Visits in the quietest 3 months"),
        ("7. Look into the fall after 2016", f"Visits went from {peak[2016]:,} in 2016 to {peak[2019]:,} in 2019, a drop of {pct(1 - peak[2019] / peak[2016], 0)} before the pandemic. This may be real or it may come from how the reviews were collected.",
         "Check with the data owner. If it is real, run a win-back campaign for past visitors, because 76% of repeat visitors keep the same travel style.", "Yearly visits, repeat share"),
    ]
    for title, evidence, action, track in recs:
        st.markdown(f'<div class="rec"><b>{title}</b><br>{evidence}<br><small>Action: {action}<br>Track: {track}</small></div>', unsafe_allow_html=True)

    ui.section("Yogyakarta needs a different story", f"Yogyakarta Palace averages {palace.Rating:.2f} with {pct(palace.Low, 0)} disappointed visitors, and Yogyakarta overall rates {dest.loc['Yogyakarta', 'R']:.2f}.")
    ui.insight("Look at the Palace visit experience: queues, guide quality, opening hours and signage. A short fix list from review comments would be the next step, because the data set holds ratings only.")

# ------------------------------------------------------------------ trip planner
with tabs[5]:
    models = load_models()
    lookup = df.drop_duplicates("Country").set_index("Country")[["Continent", "Region"]]
    att_meta = attractions.set_index("Attraction")
    pop_share = df.Attraction.value_counts(normalize=True)
    ui.section("Plan a trip", "Tell us a little about the traveller. We predict the likely travel style, recommend places and warn about risky choices.")

    with st.form("planner"):
        a, b, c = st.columns(3)
        country = a.selectbox("Home country", sorted(lookup.index), index=sorted(lookup.index).index("Australia"))
        month = b.selectbox("Travel month", MONTHS, index=6)
        known = c.selectbox("Who are you travelling with?", ["Not sure, predict it"] + MODES)
        a, b, c = st.columns(3)
        prev_mode = a.selectbox("Last trip style (optional)", ["None"] + MODES)
        dest_pref = b.selectbox("Preferred destination", ["Anywhere"] + sorted(attractions.Destination.unique()))
        type_pref = c.selectbox("Main interest", ["Anything"] + sorted(attractions.AttractionType.unique()))
        liked_names = st.multiselect("Places you already visited and liked (optional)", sorted(attractions.Attraction))
        ratings = {n: st.slider(f"Your rating for {n}", 1, 5, 5, key=f"r_{n}") for n in liked_names}
        go_btn = st.form_submit_button("✨ Plan my trip", width="stretch")

    if go_btn:
        cont, reg = lookup.loc[country, "Continent"], lookup.loc[country, "Region"]
        month_n = MONTHS.index(month) + 1

        def build(att_names, mode=None, prev="None", model_key="cls"):
            rows = pd.DataFrame({"Attraction": att_names})
            rows["AttractionType"] = rows.Attraction.map(att_meta.AttractionType)
            rows["Destination"] = rows.Attraction.map(att_meta.Destination)
            rows["Continent"], rows["Region"], rows["Country"] = cont, reg, country
            rows["PrevMode"] = prev
            rows["VisitMode"] = mode or "Couples"
            rows["MonthSin"], rows["MonthCos"] = np.sin(2 * np.pi * month_n / 12), np.cos(2 * np.pi * month_n / 12)
            rows["IsDomestic"] = int(country == "Indonesia")
            rows["HasHistory"] = int(prev != "None")
            rows["VisitNumber"] = 1 + rows["HasHistory"]
            rows["PrevAvgRating"] = np.nan
            rows["AttrPopularity"] = rows.Attraction.map(models[model_key]["pop_map"]).fillna(0)
            return rows

        # visit mode prediction: average over all attractions, weighted by how often each is visited
        names = list(attractions.Attraction)
        probs = models["cls"]["pipeline"].predict_proba(build(names, prev=prev_mode)[CLS_CAT + NUM_COLS])
        w = pop_share.reindex(names).values
        mode_prob = pd.Series((probs * w[:, None]).sum(0) / w.sum(), index=models["cls"]["classes"]).sort_values(ascending=False)
        mode = mode_prob.index[0] if known.startswith("Not sure") else known

        left, right = st.columns([1, 1.4])
        with left:
            ui.section("Likely travel style")
            ui.insight(f"Most likely: <b>{mode_prob.index[0]}</b> ({mode_prob.iloc[0]:.0%}). Second: <b>{mode_prob.index[1]}</b> ({mode_prob.iloc[1]:.0%}).")
            fig = px.bar(x=mode_prob.values, y=mode_prob.index, orientation="h", color=mode_prob.index, color_discrete_map=ui.MODE_COLORS)
            fig.update_layout(showlegend=False, xaxis_tickformat=".0%", yaxis=dict(autorange="reversed"), xaxis_title="", yaxis_title="")
            st.plotly_chart(ui.style(fig, 300), width="stretch")
            if prev_mode == "None":
                st.caption("Treat this as a soft hint. For first-time visitors the model is right about 36% of the time, and always guessing Couples would be right about 41.5%.")
            else:
                st.caption("Returning travellers usually repeat their last travel style, so this guess is more reliable (about 74% accurate in testing).")
        with right:
            ui.section("Recommended attractions", f"Planning for a {mode.lower()} trip from {country} in {month}.")
            rec = models["rec"].recommend(country, mode, ratings, None if type_pref == "Anything" else type_pref,
                                          None if dest_pref == "Anywhere" else dest_pref, k=5)
            rec_rows = build(list(rec["index"]), mode=mode, prev=prev_mode)
            cols = REG_CAT + NUM_COLS
            rec["Expected"] = np.clip(models["reg"]["pipeline"].predict(rec_rows[cols]), 1, 5)
            rec["Risk"] = models["risk"]["pipeline"].predict_proba(rec_rows[cols])[:, 1]
            for i, r in rec.iterrows():
                st.markdown(f'<div class="rec"><b>#{i + 1} {r["index"]}</b> <small>{r.AttractionType} · {r.Destination}</small><br>'
                            f'Why: {r.Why}<br><small>Average rating {r.AvgRating:.2f} · {r.Visits:,} visits · model expects {r.Expected:.2f} stars for you · '
                            f'chance of disappointment {r.Risk:.0%} (lower is safer)</small></div>', unsafe_allow_html=True)
    else:
        ui.insight("Fill the form and press <b>Plan my trip</b>. Everything works with only the home country and month.")

# ------------------------------------------------------------------ model lab
with tabs[6]:
    if "classification_models" not in R:
        st.info("Run src/train_models.py first to create the model results.")
        st.stop()
    S = R["summary"]
    ui.section("How the models were built", f"Travellers were split so nobody is in both groups: {S['train_users']:,} users for training and {S['test_users']:,} for testing. Models were compared with 3-fold cross validation on the training users only.")
    cm, rm = R["classification_models"], R["regression_models"]
    bc, br = cm[cm.Model == S["classification_best"]].iloc[0], rm[rm.Model == S["regression_best"]].iloc[0]
    base_c, base_r = cm.iloc[0], rm.iloc[0]
    c = st.columns(4)
    ui.kpi(c[0], "Visit mode model", S["classification_best"], f"accuracy {bc.Accuracy:.1%} vs {base_c.Accuracy:.1%} baseline", ui.TEAL)
    ui.kpi(c[1], "Macro F1", f"{bc['Macro F1']:.3f}", f"baseline {base_c['Macro F1']:.3f}", ui.SKY)
    ui.kpi(c[2], "Rating model", S["regression_best"], f"RMSE {br.RMSE:.3f} vs {base_r.RMSE:.3f} baseline", ui.SAND)
    ui.kpi(c[3], "R²", f"{br.R2:.3f}", f"within 1 star: {br['Within 1 Star']:.0%}", ui.CORAL)

    a, b = st.columns(2)
    with a:
        ui.section("Classification: predict visit mode")
        st.dataframe(cm, hide_index=True, width="stretch")
        melt = cm.melt(id_vars="Model", value_vars=["Accuracy", "Macro F1"])
        fig = px.bar(melt, x="Model", y="value", color="variable", barmode="group", color_discrete_sequence=[ui.TEAL, ui.SAND])
        fig.update_layout(legend_title="", xaxis_title="", yaxis_title="")
        st.plotly_chart(ui.style(fig, 320), width="stretch")
    with b:
        ui.section("Regression: predict rating")
        st.dataframe(rm, hide_index=True, width="stretch")
        fig = px.bar(rm, x="Model", y="RMSE", color_discrete_sequence=[ui.CORAL], text="RMSE")
        fig.update_layout(yaxis_range=[0.8, 1.0], xaxis_title="")
        st.plotly_chart(ui.style(fig, 320), width="stretch")

    a, b = st.columns(2)
    with a:
        ui.section("Visit mode: where the model is right")
        cmx = R["confusion_matrix"].set_index("Unnamed: 0")
        fig = px.imshow(cmx.div(cmx.sum(1), axis=0).values, x=cmx.columns, y=cmx.index, text_auto=".0%", color_continuous_scale=ui.SCALE, labels=dict(x="Predicted", y="Actual"))
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(ui.style(fig, 360), width="stretch")
        st.dataframe(R["classification_per_class"].rename(columns={"Unnamed: 0": "Mode"}), hide_index=True, width="stretch")
        st.markdown("**First visit vs returning traveller (accuracy)**")
        st.dataframe(R["classification_by_history"].rename(columns={"Unnamed: 0": "Group"}), hide_index=True, width="stretch")
        st.caption("The model is weak for first-time visitors and strong for returning ones, but the simple rule 'same as last trip' is just as good. Its real skill is learning that people repeat their travel style.")
    with b:
        ui.section("What drives the predictions", "Permutation importance: score drop when a column is shuffled.")
        imp_name = "classification_importance" if "classification_importance" in R else "regression_importance"
        imp = pd.concat([R["regression_importance"].assign(Model="Rating"), R.get("classification_importance", pd.DataFrame()).assign(Model="Visit mode")])
        fig = px.bar(imp.sort_values("Importance").groupby("Model").tail(7), x="Importance", y="Feature", color="Model", orientation="h", barmode="group",
                     color_discrete_map={"Rating": ui.SAND, "Visit mode": ui.TEAL})
        st.plotly_chart(ui.style(fig, 420), width="stretch")

    a, b = st.columns(2)
    with a:
        ui.section("Recommender test", "Hit rate = chance the next place the person really visited is in the top K.")
        st.dataframe(R["recommender_eval"], hide_index=True, width="stretch")
        st.caption("For new travellers the profile based list beats plain popularity. For returning travellers, adding their history did not beat popularity "
                   "(only 30 attractions and a few repeat users), so the history part is kept small and works as personal taste only.")
        rr = R["recommender_rating_rmse"]
        st.caption(f"Rating guess RMSE: attraction average {rr['Attraction average RMSE']:.3f} vs collaborative filtering {rr['Collaborative filtering RMSE']:.3f}.")
    with b:
        ui.section("Extra model: risk of a 1-2 star review")
        st.json(S["low_rating_risk"])
        st.caption("Top 20% riskiest visits catch this share of all low ratings (random would catch 20%).")

    ui.section("Assumptions, limitations and possible bias")
    l1, l2 = st.columns(2)
    ui.card(l1, "What the models assume", "Past visit patterns continue. Only visits to 30 attractions in three Indonesian destinations are covered, so predictions do not apply to other countries. Ratings are self reported by people who chose to review.", "ASSUMPTIONS", ui.SKY)
    ui.card(l2, "Known limits", "Ratings are only weakly predictable (R² is low) because mood and service on the day matter most. Business travellers are only 1.2% of visits, so that class is hard to predict. Updated_Item.xlsx holds 1,668 made-up attractions with no visits, so it was not used.", "LIMITS", ui.CORAL)
    l1, l2 = st.columns(2)
    ui.card(l1, "Possible bias", "Australia, the UK and the US dominate the data, so the models know these markets best. Check the accuracy by continent below before using a prediction for a small market such as Africa.", "BIAS", ui.SAND)
    ui.card(l2, "Deployment notes", "The models are small and load in under a second, so one Streamlit instance is enough. For production: log each prediction, track rating drift monthly, retrain every quarter, and add a feedback button to collect real outcomes.", "DEPLOYMENT", ui.MINT)
    a, b = st.columns(2)
    with a:
        st.markdown("**Visit mode accuracy by traveller continent**")
        st.dataframe(R["classification_by_continent"], width="stretch")
    with b:
        st.markdown("**Rating error (MAE) by traveller continent**")
        st.dataframe(R["regression_by_continent"], width="stretch")
