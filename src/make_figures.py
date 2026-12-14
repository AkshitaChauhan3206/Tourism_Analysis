"""Step 3: draw the charts used in the PDF report. Images are saved in report/figures."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import ROOT, load_master

FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RES = ROOT / "data" / "results"
TEAL, CORAL, SAND, NAVY, LAV = "#1E8A8A", "#E5604D", "#E9B44C", "#0F3D4A", "#8C7AE6"
MODES = ["Couples", "Family", "Friends", "Solo", "Business"]
MODE_COL = {"Couples": CORAL, "Family": SAND, "Friends": TEAL, "Solo": LAV, "Business": NAVY}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
sns.set_theme(style="whitegrid", font_scale=1.0, rc={"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close()


def fig_timeline(df):
    m = df.groupby("VisitDate").size()
    plt.figure(figsize=(9, 3.4))
    plt.fill_between(m.index, m.values, color=TEAL, alpha=0.35)
    plt.plot(m.index, m.values, color=TEAL, lw=1.6)
    plt.title("Visits per month, 2013 to 2022")
    plt.ylabel("Visits")
    save("01_timeline")


def fig_ratings(df):
    r = df["Rating"].value_counts(normalize=True).sort_index() * 100
    plt.figure(figsize=(5.2, 3.4))
    bars = plt.bar(r.index.astype(str), r.values, color=[CORAL, "#F08A6B", SAND, "#7BC8A4", TEAL])
    plt.bar_label(bars, fmt="%.1f%%", padding=2)
    plt.title("How visitors rate their visit")
    plt.xlabel("Stars")
    plt.ylabel("Share of visits (%)")
    save("02_ratings")


def fig_countries(df):
    c = df.groupby("Country").agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).nlargest(12, "Visits").sort_values("Visits")
    plt.figure(figsize=(7, 4.2))
    bars = plt.barh(c.index, c.Visits, color=plt.cm.RdYlGn((c.Rating - 3.9) / 0.4))
    plt.bar_label(bars, labels=[f"{v:,}  ({r:.2f}★)" for v, r in zip(c.Visits, c.Rating)], padding=3, fontsize=8)
    plt.xlim(0, c.Visits.max() * 1.3)
    plt.title("Top 12 origin countries (colour = average rating)")
    save("03_countries")


def fig_month(df):
    s = df[df.VisitYear <= 2019].groupby("VisitMonth").agg(Visits=("Rating", "size"), Rating=("Rating", "mean"))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(MONTHS, s.Visits, color=TEAL, alpha=0.8)
    ax2 = ax.twinx()
    ax2.plot(MONTHS, s.Rating, color=CORAL, marker="o", lw=2)
    ax2.set_ylim(3.9, 4.35)
    ax2.grid(False)
    ax.set_ylabel("Visits")
    ax2.set_ylabel("Average rating", color=CORAL)
    ax.set_title("Visits (bars) and average rating (line) by month, 2013 to 2019")
    save("04_months")


def fig_bubble(df):
    a = df.groupby(["Attraction", "Destination"]).agg(Visits=("Rating", "size"), Rating=("Rating", "mean")).reset_index()
    colors = {"Bali": TEAL, "Yogyakarta": SAND, "Malang": CORAL}
    plt.figure(figsize=(8, 5))
    for dest, g in a.groupby("Destination"):
        plt.scatter(g.Visits, g.Rating, s=g.Visits / 12 + 25, color=colors[dest], alpha=0.75, label=dest, edgecolor="white")
    for _, r in a[(a.Visits > 3000) | (a.Rating < 3.7) | (a.Rating > 4.6)].iterrows():
        plt.annotate(r.Attraction.split(" - ")[0].replace(" National Park", "").replace(" Sanctuary", ""), (r.Visits, r.Rating), fontsize=7, xytext=(4, 4), textcoords="offset points")
    plt.axhline(df.Rating.mean(), color="grey", ls=":")
    plt.xscale("log")
    plt.xlabel("Visits (log scale)")
    plt.ylabel("Average rating")
    plt.title("Popular is not the same as loved")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=d) for d, c in colors.items()]
    plt.legend(handles=handles, title="Destination", loc="upper left", fontsize=8)
    save("05_bubble")


def fig_weak_strong(df):
    a = df.groupby("Attraction").agg(Visits=("Rating", "size"), Rating=("Rating", "mean"), Low=("LowRating", "mean"))
    a = a[a.Visits >= 500].sort_values("Rating")
    plt.figure(figsize=(7.5, 4.6))
    bars = plt.barh(a.index.str.slice(0, 34), a.Rating, color=plt.cm.RdYlGn((a.Rating - 3.3) / 1.4))
    plt.bar_label(bars, labels=[f"{r:.2f}  |  {l:.0%} low" for r, l in zip(a.Rating, a.Low)], padding=3, fontsize=7)
    plt.xlim(3, 5.1)
    plt.title("Average rating of attractions with 500+ visits (and share of 1-2 star)")
    save("06_attraction_ratings")


def fig_types(df):
    t = df.groupby("AttractionType").agg(Visits=("Rating", "size"), Rating=("Rating", "mean"))
    t = t[t.Visits >= 300].sort_values("Rating")
    plt.figure(figsize=(7, 4))
    bars = plt.barh(t.index, t.Rating, color=TEAL)
    plt.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    plt.xlim(3.4, 4.8)
    plt.title("Average rating by attraction type (300+ visits)")
    save("07_types")


def fig_modes(df):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.5]})
    share = df.VisitMode.value_counts(normalize=True).reindex(MODES) * 100
    bars = ax[0].bar(MODES, share.values, color=[MODE_COL[m] for m in MODES])
    ax[0].bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8)
    ax[0].set_title("Visit mode share")
    ax[0].tick_params(axis="x", rotation=30)
    p = pd.crosstab(df.Continent, df.VisitMode, normalize="index").reindex(columns=MODES) * 100
    sns.heatmap(p, annot=True, fmt=".0f", cmap="YlGnBu", cbar=False, ax=ax[1])
    ax[1].set_title("Visit mode by continent (% of row)")
    ax[1].set_ylabel("")
    save("08_modes")


def fig_mode_type(df):
    top = df.AttractionType.value_counts().index[:12]
    p = pd.crosstab(df.AttractionType, df.VisitMode, normalize="index").reindex(columns=MODES).loc[top] * 100
    plt.figure(figsize=(7, 4.6))
    sns.heatmap(p, annot=True, fmt=".0f", cmap="YlOrRd", cbar=False)
    plt.title("Who visits which type of attraction (% of row)")
    plt.ylabel("")
    save("09_mode_type")


def fig_mode_year(df):
    y = pd.crosstab(df.VisitYear, df.VisitMode, normalize="index").reindex(columns=MODES).loc[:2019] * 100
    plt.figure(figsize=(7, 3.4))
    plt.stackplot(y.index, y.T.values, labels=MODES, colors=[MODE_COL[m] for m in MODES], alpha=0.9)
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
    plt.title("Visit mode mix by year (%)")
    save("10_mode_year")


def fig_models():
    cm, rm = pd.read_csv(RES / "classification_models.csv"), pd.read_csv(RES / "regression_models.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(cm))
    ax[0].bar(x - 0.2, cm["Accuracy"], 0.4, color=TEAL, label="Accuracy")
    ax[0].bar(x + 0.2, cm["Macro F1"], 0.4, color=SAND, label="Macro F1")
    ax[0].set_xticks(x, cm["Model"], rotation=25, ha="right", fontsize=8)
    ax[0].set_title("Visit mode models (test set)")
    ax[0].legend()
    bars = ax[1].bar(rm["Model"], rm["RMSE"], color=CORAL)
    ax[1].bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax[1].set_ylim(0.8, 1.0)
    ax[1].set_xticks(range(len(rm)), rm["Model"], rotation=25, ha="right", fontsize=8)
    ax[1].set_title("Rating models: RMSE (lower is better)")
    save("11_models")


def fig_confusion_importance():
    c = pd.read_csv(RES / "confusion_matrix.csv", index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    sns.heatmap(c.div(c.sum(1), axis=0) * 100, annot=True, fmt=".0f", cmap="YlGnBu", cbar=False, ax=ax[0])
    ax[0].set_title("Visit mode: actual (rows) vs predicted (columns), % of row")
    ax[0].title.set_fontsize(9)
    imp = pd.concat([pd.read_csv(RES / "classification_importance.csv").assign(M="Visit mode").head(5),
                     pd.read_csv(RES / "regression_importance.csv").assign(M="Rating").head(5)])
    sns.barplot(data=imp, y="Feature", x="Importance", hue="M", palette=[TEAL, SAND], ax=ax[1])
    ax[1].set_title("What matters most (permutation importance)")
    ax[1].legend(title="")
    save("12_confusion_importance")


def fig_recommender():
    r = pd.read_csv(RES / "recommender_eval.csv")
    r = r[r.K == 5]
    plt.figure(figsize=(6.4, 3.4))
    r["Label"] = r["Test"] + "\n" + r["Method"].str.replace(" (", "\n(", regex=False)
    bars = plt.bar(r["Label"], r["Hit Rate"] * 100, color=[SAND, TEAL, SAND, TEAL])
    plt.bar_label(bars, fmt="%.1f%%", padding=2)
    plt.ylim(0, 100)
    plt.xticks(fontsize=7)
    plt.title("Recommender: is the real next place in the top 5?")
    plt.ylabel("Hit rate (%)")
    save("13_recommender")


def fig_segments():
    s = pd.read_csv(RES / "country_segments.csv")
    colors = {"Family-led": SAND, "Couples-led": CORAL, "Friends-led": TEAL}
    plt.figure(figsize=(7.4, 5))
    for name, g in s.groupby("SegmentName"):
        plt.scatter(g.Family * 100, g.Couples * 100, s=g.Visits / 25 + 30, color=colors[name], alpha=0.75, label=name, edgecolor="white")
    for _, r in s[s.Visits > 900].iterrows():
        plt.annotate(r.Country, (r.Family * 100, r.Couples * 100), fontsize=7, xytext=(4, 4), textcoords="offset points")
    plt.xlabel("Family share of visits (%)")
    plt.ylabel("Couples share of visits (%)")
    plt.title("Country segments (bubble size = visits)")
    plt.legend()
    save("14_segments")


def fig_data_model():
    fig, ax = plt.subplots(figsize=(9, 4.3))
    ax.axis("off")
    boxes = {"Transaction": (0.40, 0.72), "User": (0.08, 0.72), "Item": (0.72, 0.72), "Type": (0.88, 0.38), "Mode": (0.40, 0.38),
             "City": (0.24, 0.45), "Country": (0.08, 0.10), "Region": (0.30, 0.10), "Continent": (0.52, 0.10), "Updated_Item": (0.78, 0.10)}
    notes = {"Transaction": "52,930 visits", "User": "33,530 users", "Item": "30 attractions", "Type": "17 types", "Mode": "5 visit modes",
             "City": "9,143 cities", "Country": "165 countries", "Region": "22 regions", "Continent": "6 rows", "Updated_Item": "1,698 rows (not used)"}
    for name, (x, y) in boxes.items():
        ax.text(x, y, f"{name}\n{notes[name]}", ha="center", va="center", fontsize=8, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.5", fc=CORAL if name == "Updated_Item" else (NAVY if name == "Transaction" else TEAL), ec="none"))
    links = [("Transaction", "User"), ("Transaction", "Item"), ("Transaction", "Mode"), ("Item", "Type"), ("User", "City"),
             ("User", "Country"), ("Country", "Region"), ("Region", "Continent")]
    for a, b in links:
        ax.annotate("", xy=boxes[b], xytext=boxes[a], arrowprops=dict(arrowstyle="->", color="grey", lw=1.2, shrinkA=22, shrinkB=22))
    ax.set_title("How the 10 files connect")
    save("00_data_model")


if __name__ == "__main__":
    data = load_master()
    for f in (fig_timeline, fig_ratings, fig_countries, fig_month, fig_bubble, fig_weak_strong, fig_types, fig_modes,
              fig_mode_type, fig_mode_year):
        f(data)
    fig_models(); fig_confusion_importance(); fig_recommender(); fig_segments(); fig_data_model()
    print(sorted(p.name for p in FIG.iterdir()))
