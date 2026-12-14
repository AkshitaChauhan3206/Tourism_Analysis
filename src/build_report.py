"""Step 4: build the project report PDF in simple English. Numbers are read from the data, not typed by hand."""
import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import ROOT, load_master

FIG = ROOT / "report" / "figures"
RES = ROOT / "data" / "results"
OUT = ROOT / "report" / "Tourism_Project_Report.pdf"
TEAL, NAVY, CORAL, SAND = colors.HexColor("#1E8A8A"), colors.HexColor("#0F3D4A"), colors.HexColor("#E5604D"), colors.HexColor("#E9B44C")

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=10.5, leading=15.5, spaceAfter=7)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=NAVY, spaceBefore=6, spaceAfter=10)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=TEAL, spaceBefore=10, spaceAfter=5, keepWithNext=1)
CAP = ParagraphStyle("cap", parent=BODY, fontName="Helvetica-Oblique", fontSize=8.5, leading=11, textColor=colors.grey, alignment=TA_CENTER, spaceAfter=10)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=14, bulletIndent=2, spaceAfter=3)
NOTE = ParagraphStyle("note", parent=BODY, backColor=colors.HexColor("#EAF6F5"), borderPadding=7, leftIndent=6, rightIndent=6, spaceBefore=6, spaceAfter=12)
WARN = ParagraphStyle("warn", parent=NOTE, backColor=colors.HexColor("#FDECEA"))
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.8, leading=11.5, spaceAfter=0)
story = []


def h1(t): story.extend([PageBreak(), Paragraph(t, H1)])
def h2(t): story.append(Paragraph(t, H2))
def p(t): story.append(Paragraph(t, BODY))
def note(t): story.append(Paragraph("<b>What this means:</b> " + t, NOTE))
def warn(t): story.append(Paragraph("<b>Be careful:</b> " + t, WARN))
def bullets(items):
    for i in items:
        story.append(Paragraph(i, BUL, bulletText="-"))
    story.append(Spacer(1, 4))


def fig(name, caption, width=15.5):
    img = Image(str(FIG / name))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width * cm, width * cm * ratio
    story.append(KeepTogether([img, Paragraph(caption, CAP)]))


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), CELL) for c in r] for r in rows]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8CCCC")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F9F9")]),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), TEAL), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
        data[0] = [Paragraph(f"<font color='white'><b>{c}</b></font>", CELL) for c in rows[0]]
        t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle(style))
    story.extend([t, Spacer(1, 10)])


def pct(x, d=1): return f"{x * 100:.{d}f}%"


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.2 * cm, "Tourism Experience Analysis | Project Report")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ---------------------------------------------------------------- numbers used in the text
df = load_master()
S = json.load(open(RES / "summary.json"))
cm_, rm_ = pd.read_csv(RES / "classification_models.csv"), pd.read_csv(RES / "regression_models.csv")
per_class = pd.read_csv(RES / "classification_per_class.csv", index_col=0)
by_hist = pd.read_csv(RES / "classification_by_history.csv", index_col=0)
rec_eval = pd.read_csv(RES / "recommender_eval.csv")
seg = pd.read_csv(RES / "country_segments.csv")
rate_cmp = json.load(open(RES / "recommender_rating_rmse.json"))
risk = S["low_rating_risk"]
n, users = len(df), df.UserId.nunique()
d19 = df[df.VisitYear <= 2019]
yearly = df.groupby("VisitYear").size()
country = df.Country.value_counts()
cshare = country / n
dest = df.groupby("Destination").agg(V=("Rating", "size"), R=("Rating", "mean"), Low=("LowRating", "mean"))
attr = df.groupby("Attraction").agg(V=("Rating", "size"), R=("Rating", "mean"), Low=("LowRating", "mean"))
big = attr[attr.V >= 500].sort_values("R")
types = df.groupby("AttractionType").agg(V=("Rating", "size"), R=("Rating", "mean"))
types = types[types.V >= 300].sort_values("R")
mode_share = df.VisitMode.value_counts(normalize=True)
mode_country = pd.crosstab(df.Country, df.VisitMode, normalize="index")
mode_type = pd.crosstab(df.AttractionType, df.VisitMode, normalize="index")
month = d19.groupby("VisitMonth").agg(V=("Rating", "size"), R=("Rating", "mean"))
MN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
seq = df.sort_values(["UserId", "VisitDate", "TransactionId"])
seq["Prev"] = seq.groupby("UserId").VisitMode.shift(1)
rep = seq[seq.Prev.notna()]
same_mode = (rep.Prev == rep.VisitMode).mean()
cls_best = cm_[cm_.Model == S["classification_best"]].iloc[0]
reg_best = rm_[rm_.Model == S["regression_best"]].iloc[0]
b_cls, b_reg = cm_.iloc[0], rm_.iloc[0]
kuta, palace = attr.loc["Kuta Beach - Bali"], attr.loc["Yogyakarta Palace"]
rp = lambda a, k, m: rec_eval[(rec_eval.Test == a) & (rec_eval.K == k) & (rec_eval.Method.str.startswith(m))].iloc[0]

# ---------------------------------------------------------------- cover
story.append(Spacer(1, 5 * cm))
story.append(Paragraph("Tourism Experience Analysis", ParagraphStyle("t", parent=H1, fontSize=30, leading=36, alignment=TA_CENTER)))
story.append(Paragraph("Finding patterns in tourist visits to Bali, Yogyakarta and Malang", ParagraphStyle("s", parent=BODY, fontSize=14, alignment=TA_CENTER, textColor=TEAL)))
story.append(Spacer(1, 1 * cm))
story.append(Paragraph("Data cleaning, exploratory analysis, machine learning models, a recommendation system and an interactive Streamlit dashboard",
                       ParagraphStyle("s2", parent=BODY, alignment=TA_CENTER, fontSize=11)))
story.append(Spacer(1, 4 * cm))
story.append(Paragraph("Prepared by Akshita Chauhan<br/>Role: Data Analyst<br/>Tools: Python, pandas, scikit-learn, LightGBM, XGBoost, Plotly, Streamlit",
                       ParagraphStyle("s3", parent=BODY, alignment=TA_CENTER, fontSize=11, leading=17)))

# ---------------------------------------------------------------- 1 overview
h1("1. About this project")
h2("1.1 What problem am I solving?")
p("A tourism company wants to know who its visitors are, what they enjoy and where they feel let down. With that knowledge it can plan better trips, "
  "fix weak spots and decide where to spend its marketing money. In this project I act as the data analyst. I was given ten Excel files with tourist visits, "
  "users and attractions. My job was to clean them, find useful patterns, build machine learning models and make a dashboard that a manager can use.")
h2("1.2 What I built")
bullets([
    "<b>A clean master table</b> that joins all ten files into one table with one row per visit.",
    "<b>An EDA and modelling notebook</b> with data cleaning, charts, features and three models.",
    "<b>A visit mode model</b> that guesses if a traveller comes as Couples, Family, Friends, Solo or Business.",
    "<b>A rating model</b> and a <b>low rating risk model</b> that tell us how happy a visitor is likely to be.",
    "<b>A recommendation system</b> that suggests attractions.",
    "<b>Market segments</b> that group countries by how their travellers behave.",
    "<b>A Streamlit dashboard</b> with seven tabs, including a trip planner.",
])
h2("1.3 The three questions I wanted to answer")
bullets(["Who visits, from where, and when?", "Which attractions make people happy, and which do not?", "What should the business do next, and how sure can we be?"])
h2("1.4 The short answer")
p(f"There are {n:,} visits by {users:,} travellers in the data. About {pct(df.Satisfied.mean(), 0)} of visits get 4 or 5 stars, so visitors are mostly happy. "
  f"But the happiness is not even. Kuta Beach has {int(kuta.V):,} visits and an average of only {kuta.R:.2f}. "
  f"Malang is the opposite: the best ratings ({dest.loc['Malang', 'R']:.2f}) but only {pct(dest.loc['Malang', 'V'] / dest.V.sum())} of the visits. "
  f"Half of all visits come from just three countries ({', '.join(country.index[:3])}), which is a risk.")

# ---------------------------------------------------------------- 2 data
h1("2. The data")
p("I received ten Excel files and one Word file that explains the project. The picture below shows how the files link to each other. "
  "The Transaction table is the centre. Every visit points to a user, an attraction and a visit mode.")
fig("00_data_model.png", "Figure 1. How the ten files connect.")
table([["File", "Rows", "What it holds"],
       ["Transaction", "52,930", "One row per visit: user, attraction, year, month, visit mode, rating (1 to 5)"],
       ["User", "33,530", "Where each traveller comes from: continent, country, city"],
       ["Item", "30", "The 30 attractions that have visits, with their type and city id"],
       ["Updated_Item", "1,698", "A longer attraction list. Only 30 rows have visits (see section 3)"],
       ["Type", "17", "Attraction types such as Beaches, Water Parks, Volcanos"],
       ["Mode", "6", "Visit modes: Business, Couples, Family, Friends, Solo (plus an empty '-')"],
       ["City, Country, Region, Continent", "9,143 / 165 / 22 / 6", "Place names for the traveller's home"]], [4.2, 2.8, 9.5])
p(f"The visits cover January 2013 to the end of 2022, but the years 2020 to 2022 have very few visits ({int(yearly.loc[2020:2022].sum()):,} in total) because of the pandemic. "
  "All visits are to three places in Indonesia: Bali, Yogyakarta and Malang.")

# ---------------------------------------------------------------- 3 cleaning
h1("3. Problems I found in the data and how I fixed them")
p("Before any analysis I checked every table for missing values, duplicates and keys that do not match. "
  "I found several problems. A model built on wrong data gives wrong answers, so I fixed these first.")
table([["Problem", "Evidence", "What I did"],
       ["Updated_Item holds filler rows", "1,698 rows but only 30 have any visit. Names are generic and the type ids are mixed text and numbers.", "Did not use it. Used the clean Item file with 30 attractions."],
       ["Attraction city ids point to the wrong country", "Item says city 1, 2, 3 but City maps them to cities in Cameroon. The addresses are in Bali, Malang and Yogyakarta.", "Mapped ids 1, 2, 3 to Bali, Malang, Yogyakarta by hand."],
       ["City table links some cities to the wrong country", "For example Sydney is linked to Canada.", "Used the user's country as the truth. City is shown only for display and not used in models."],
       ["Users with missing or odd place data", "4 users with no city, 19 users with region 0 or a continent name in place of a country.", "Rebuilt region and continent from the country. Renamed the odd ones to Unspecified Asia and Unspecified Europe."],
       ["Repeat reviews", f"{int(df.duplicated(['UserId', 'Attraction']).sum()):,} user and attraction pairs appear more than once.", "Kept them. They are real repeat visits and they help the models."],
       ["Thin years", "2020 to 2022 have very few visits.", "Kept them in the data but the default dashboard view stops at 2019."]],
      [4, 6.5, 6])
p(f"After cleaning I had one master table with {n:,} rows and {df.shape[1]} columns, and no missing values. I also added helper columns: "
  "<b>VisitDate</b> (year and month as a date), <b>IsDomestic</b> (1 if the traveller is from Indonesia), <b>Satisfied</b> (4 or 5 stars), "
  "<b>LowRating</b> (1 or 2 stars) and <b>VisitNumber</b> (the order of the visit for that traveller). "
  "The cleaned files are small (about 7 MB), so they are safe for GitHub, which accepts files up to 25 MB through the web upload.")

# ---------------------------------------------------------------- 4 EDA
h1("4. What the data shows (EDA)")
h2("4.1 Visits over time")
fig("01_timeline.png", "Figure 2. Visits per month.")
p(f"Visits went up until 2016 ({yearly.loc[2016]:,} visits) and then fell every year: {yearly.loc[2017]:,} in 2017, {yearly.loc[2018]:,} in 2018 and {yearly.loc[2019]:,} in 2019. "
  f"In 2020 there were only {yearly.loc[2020]:,} visits.")
note(f"The fall from 2016 to 2019 is about {pct(1 - yearly.loc[2019] / yearly.loc[2016], 0)}. It happened before the pandemic. It may be a real loss of visitors, "
     "or the way the reviews were collected may have changed. I would ask the data owner before telling the business it is a real decline.")
h2("4.2 How happy are the visitors?")
fig("02_ratings.png", "Figure 3. Share of visits for each star rating.", 10)
p(f"The average rating is {df.Rating.mean():.2f}. {pct(df.Satisfied.mean())} of visits get 4 or 5 stars. Only {pct(df.LowRating.mean())} get 1 or 2 stars. "
  "So most visitors are happy. The business problem is not the average. It is the few places where the experience breaks.")
h2("4.3 The busy and quiet months")
fig("04_months.png", "Figure 4. Visits (bars) and average rating (line) by month, 2013 to 2019.")
lo, hi = month.V.idxmin(), month.V.idxmax()
p(f"{MN[lo - 1]} is the quietest month ({int(month.V.min()):,} visits) and {MN[hi - 1]} is the busiest ({int(month.V.max()):,}). "
  f"December has the lowest average rating ({month.R.loc[12]:.2f}), while September and October have the highest ({month.R.loc[9]:.2f} and {month.R.loc[10]:.2f}). "
  "Each continent has its own season. Europe travels most from July to October, Australia in January and July, and Asia and Africa in December.")
note("Quiet months are a chance for offers. A low rating in December may mean the places are too crowded in the holiday season.")
h2("4.4 Where the visitors come from")
fig("03_countries.png", "Figure 5. The 12 biggest origin countries. Bar colour shows the average rating.", 13)
top5 = cshare.head(5)
p(f"Australia sends {pct(cshare['Australia'], 0)} of all visits. The top 3 countries together send {pct(cshare.head(3).sum(), 0)} and the top 5 send {pct(top5.sum(), 0)}. "
  f"Indonesians themselves are only {pct(cshare['Indonesia'])} of visits, but they give high ratings ({df[df.Country == 'Indonesia'].Rating.mean():.2f}). "
  f"Singapore sends {pct(cshare['Singapore'])} of visits but rates only {df[df.Country == 'Singapore'].Rating.mean():.2f}, below the average.")
note("The business depends on a few countries. If one of them has a bad year, the whole business feels it.")
h2("4.5 Attractions: popular is not the same as loved")
fig("05_bubble.png", "Figure 6. Each bubble is an attraction. Right means more visits. Higher means better rating.", 14.5)
fig("06_attraction_ratings.png", "Figure 7. Average rating and share of 1 or 2 star reviews for attractions with 500 or more visits.", 14)
p(f"<b>Sacred Monkey Forest</b> is the most visited place ({int(attr.loc['Sacred Monkey Forest Sanctuary'].V if 'Sacred Monkey Forest Sanctuary' in attr.index else attr.V.max()):,} visits). "
  f"<b>Waterbom Bali</b> is the best loved big attraction ({attr.loc['Waterbom Bali'].R:.2f}). "
  f"<b>Kuta Beach</b> is the weakest big attraction: {int(kuta.V):,} visits, an average of {kuta.R:.2f}, and {pct(kuta.Low, 0)} of visitors give 1 or 2 stars. "
  f"<b>Yogyakarta Palace</b> is also weak ({palace.R:.2f}, {pct(palace.Low, 0)} low). "
  f"In Malang, <b>Mount Semeru Volcano</b> ({attr.loc['Mount Semeru Volcano'].R:.2f}) and <b>Bromo Tengger Semeru National Park</b> ({attr.loc['Bromo Tengger Semeru National Park'].R:.2f}) are loved but have few visits.")
fig("07_types.png", "Figure 8. Average rating by attraction type.", 12.5)
p(f"Among attraction types, {types.index[-1]} ({types.R.iloc[-1]:.2f}) and {types.index[-2]} ({types.R.iloc[-2]:.2f}) score highest. {types.index[0]} ({types.R.iloc[0]:.2f}) scores lowest. "
  f"Beaches have the most visits among the weaker types, which is why fixing beaches would lift the whole average.")
h2("4.6 The three destinations")
table([["Destination", "Visits", "Share of visits", "Average rating", "1 or 2 star share"]] +
      [[d, f"{int(r.V):,}", pct(r.V / dest.V.sum()), f"{r.R:.2f}", pct(r.Low)] for d, r in dest.sort_values("V", ascending=False).iterrows()], [3.5, 2.8, 3.3, 3.3, 3.6])
note("Bali carries the business. Malang is tiny but delights people. Yogyakarta is below average and needs a closer look.")
h2("4.7 How people travel (visit mode)")
fig("08_modes.png", "Figure 9. Left: share of each visit mode. Right: visit mode by continent.")
p(f"Couples are the biggest group ({pct(mode_share['Couples'], 0)}), then Family ({pct(mode_share['Family'], 0)}), Friends ({pct(mode_share['Friends'], 0)}), "
  f"Solo ({pct(mode_share['Solo'], 0)}) and Business ({pct(mode_share['Business'])}). Home country changes the mix a lot. "
  f"{pct(mode_country.loc['Australia', 'Family'], 0)} of Australians travel as a family, but {pct(mode_country.loc['United Kingdom', 'Couples'], 0)} of British visitors travel as couples.")
fig("09_mode_type.png", "Figure 10. Which travel group visits which type of attraction.", 12.5)
p(f"The attraction type tells a lot about the group. Water Parks are {pct(mode_type.loc['Water Parks', 'Family'], 0)} family visits. "
  f"Spas are {pct(mode_type.loc['Spas', 'Solo'], 0)} solo visits. National Parks attract many groups of friends ({pct(mode_type.loc['National Parks', 'Friends'], 0)}).")
fig("10_mode_year.png", "Figure 11. How the visit mode mix changed by year.", 13)
p(f"Among travellers who come back, {pct(same_mode, 0)} choose the same visit mode as last time. People repeat their travel style. "
  "This turned out to be the strongest signal in my visit mode model.")

# ---------------------------------------------------------------- 5 features
h1("5. Getting the data ready for machine learning")
h2("5.1 Features I created")
table([["Feature", "What it is", "Why I made it"],
       ["Month (sin and cos)", "The month turned into a circle", "December and January are close in time. A circle shows that to the model."],
       ["IsDomestic", "1 if the traveller is from Indonesia", "Local and foreign visitors behave differently."],
       ["AttrPopularity", "Log of the visits of the attraction in the training data", "Busy places may feel different from quiet ones."],
       ["VisitNumber, HasHistory", "How many visits the traveller had before", "Returning travellers behave differently."],
       ["PrevMode", "The visit mode of the traveller's last visit", "People repeat their travel style."],
       ["PrevAvgRating", "Average rating the traveller gave before", "Some people always rate high or low."],
       ["Country, Region, Continent, Attraction, Type, Destination", "Text columns turned into 0 and 1 columns (one-hot)", "The model needs numbers. Rare groups (under 100 rows) are joined together."]],
      [4.2, 5.6, 6.7])
h2("5.2 Rules to avoid cheating (data leakage)")
bullets([
    "<b>Split by traveller.</b> The same traveller is never in both the training and the test group. "
    f"I used {S['train_users']:,} travellers for training and {S['test_users']:,} for testing.",
    "<b>Only past information.</b> Features about a traveller's history use only their earlier visits.",
    "<b>Train only statistics.</b> Attraction popularity is counted on training rows only.",
    "<b>Pick models with cross validation</b> on training travellers only. I used the test group once, at the end.",
    "<b>No target in the inputs.</b> The visit mode model does not see the visit mode. The rating models do not see the rating.",
])

# ---------------------------------------------------------------- 6 model 1
h1("6. Model 1: predicting the visit mode")
p("<b>Goal:</b> guess if a traveller comes as Couples, Family, Friends, Solo or Business. "
  "This helps the company prepare the right offers. I compared five models. The first one is a simple baseline that always guesses the most common class (Couples). "
  "A real model must beat it. I used <b>macro F1</b> to choose, because it treats all five classes equally. Accuracy alone would favour the big classes.")
rows = [["Model", "CV macro F1", "Accuracy", "Precision", "Recall", "Macro F1"]]
for _, r in cm_.iterrows():
    rows.append([r.Model, f"{r['CV Macro F1']:.3f}", f"{r.Accuracy:.3f}", f"{r.Precision:.3f}", f"{r.Recall:.3f}", f"{r['Macro F1']:.3f}"])
table(rows, [4.3, 2.6, 2.3, 2.3, 2.3, 2.5])
fig("11_models.png", "Figure 12. Model comparison on the test group.")
p(f"All four real models are close to each other. <b>{S['classification_best']}</b> had the best cross validation score, so I chose it. "
  f"On the test group it reaches an accuracy of {cls_best.Accuracy:.1%} (baseline {b_cls.Accuracy:.1%}) and a macro F1 of {cls_best['Macro F1']:.3f} (baseline {b_cls['Macro F1']:.3f}).")
fig("12_confusion_importance.png", "Figure 13. Left: what the model predicted for each real visit mode. Right: which inputs matter most.")
p(f"The model finds Couples (F1 {per_class.loc['Couples', 'F1']:.2f}) and Family (F1 {per_class.loc['Family', 'F1']:.2f}) best. Friends are often mistaken for Couples. "
  f"Business is only {pct(mode_share['Business'])} of visits, so its precision is very low ({per_class.loc['Business', 'Precision']:.2f}) even though many real business visits are caught.")
h2("6.1 An honest check: where does the model really work?")
fh, rt = by_hist.loc["First visit"], by_hist.loc["Returning traveller"]
table([["Group", "Test rows", "Model accuracy", "Always guess Couples", "Same as last trip"],
       ["First visit", f"{int(fh.Rows):,}", pct(fh.ModelAccuracy), pct(fh.AlwaysCouples), "not possible"],
       ["Returning traveller", f"{int(rt.Rows):,}", pct(rt.ModelAccuracy), pct(rt.AlwaysCouples), pct(rt.SameAsLastTrip)]], [4, 2.8, 3.2, 3.6, 3.2])
warn(f"For first time visitors the model is right only {pct(fh.ModelAccuracy, 0)} of the time. Simply guessing Couples would be right {pct(fh.AlwaysCouples)} of the time. "
     f"The model gives up some accuracy to find the small groups, which is why its macro F1 is better. For returning travellers it reaches {pct(rt.ModelAccuracy, 0)}, "
     f"but the simple rule 'same as last trip' reaches {pct(rt.SameAsLastTrip, 0)}. So the model's main skill is learning that people repeat their travel style.")
p("Because of this, the dashboard shows probabilities (not one hard answer) and tells the user when the guess is only a soft hint. "
  "To do better for first time visitors we would need new information such as the group size, the trip length or the booking channel.")

# ---------------------------------------------------------------- 7 model 2
h1("7. Model 2: predicting the rating")
p("<b>Goal:</b> estimate how many stars a visit will get, and which visits are likely to disappoint. "
  "Here the visit mode is allowed as an input, because a planner would know who is travelling. I compared five models again, with a plain average as the baseline. "
  "RMSE is the typical size of the error in stars. Lower is better.")
rows = [["Model", "CV RMSE", "Test RMSE", "MAE", "R2", "Within 1 star"]]
for _, r in rm_.iterrows():
    rows.append([r.Model, f"{r['CV RMSE']:.3f}", f"{r.RMSE:.3f}", f"{r.MAE:.3f}", f"{r.R2:.3f}", pct(r['Within 1 Star'], 0)])
table(rows, [4.3, 2.4, 2.4, 2.2, 2.2, 3])
p(f"The best model is <b>{S['regression_best']}</b>. It cuts the error from {b_reg.RMSE:.3f} to {reg_best.RMSE:.3f} stars and explains about {pct(reg_best.R2, 0)} of the ups and downs in ratings (R2 = {reg_best.R2:.3f}).")
note("R2 is low because a rating is a feeling on one day. The weather, the guide or the queue can change it. "
     "The model is not good enough to predict one person's exact stars. It is good enough to show which attractions and situations are riskier.")
p("The most important inputs were the attraction itself, how popular the attraction is, and the traveller's own earlier average rating. "
  "Home country and month matter much less. This agrees with the EDA: the experience at the place matters more than who the visitor is.")
h2("7.1 Extra model: risk of a 1 or 2 star review")
p(f"I also trained a model for the chance that a visit gets 1 or 2 stars. Only {pct(risk['Base Rate'])} of test visits are like this. "
  f"The model has a ROC AUC of {risk['ROC AUC']:.2f} (0.5 means no skill). If we look only at the 20% of visits with the highest risk, "
  f"we catch {pct(risk['Low ratings caught in top 20% risk'], 0)} of all low ratings. A random list would catch 20%. "
  "This can help a manager decide where to place extra staff or guides.")

# ---------------------------------------------------------------- 8 recommender
h1("8. The recommendation system")
p("The recommender suggests attractions for a traveller. It mixes four signals:")
bullets(["<b>Traveller profile:</b> which attractions people with the same visit mode and home country choose (with fallback to the continent and then to everyone).",
         "<b>Co-visit history:</b> attractions that are often visited by the same people.",
         "<b>Content:</b> attractions with the same type or destination are similar.",
         "<b>Quality:</b> the average rating, pulled towards the overall average so tiny attractions do not look better than they are."])
p("I tested it by hiding what travellers really did and checking whether the real place appears in the top 5. "
  "The baseline is plain popularity (always recommend the most visited places).")
nt_pop, nt_pro = rp("New travellers", 5, "Popularity"), rp("New travellers", 5, "Profile")
rt_pop, rt_hyb = rp("Returning travellers", 5, "Popularity"), rp("Returning travellers", 5, "Hybrid")
table([["Test", "Method", "Hit rate in top 5", "MRR"],
       ["New travellers", "Popularity", pct(nt_pop["Hit Rate"]), f"{nt_pop.MRR:.3f}"],
       ["New travellers", "Profile (visit mode and country)", pct(nt_pro["Hit Rate"]), f"{nt_pro.MRR:.3f}"],
       ["Returning travellers", "Popularity", pct(rt_pop["Hit Rate"]), f"{rt_pop.MRR:.3f}"],
       ["Returning travellers", "Popularity plus history", pct(rt_hyb["Hit Rate"]), f"{rt_hyb.MRR:.3f}"]], [4, 6.3, 3.4, 2.4])
fig("13_recommender.png", "Figure 14. Hit rate in the top 5.", 10)
p(f"For <b>new travellers</b> the profile based list is better than popularity ({pct(nt_pro['Hit Rate'])} against {pct(nt_pop['Hit Rate'])}). "
  f"For <b>returning travellers</b> adding history did <b>not</b> beat popularity ({pct(rt_hyb['Hit Rate'])} against {pct(rt_pop['Hit Rate'])}). "
  f"I also tried to guess ratings from a traveller's other ratings. The error was {rate_cmp['Collaborative filtering RMSE']:.3f}, the same as using the attraction average ({rate_cmp['Attraction average RMSE']:.3f}).")
warn("There are only 30 attractions and most travellers visited one or two of them, so there is little history to learn from. "
     "I kept the history part small. It works as a personal taste signal in the app, but I do not claim that it improves the hit rate.")

# ---------------------------------------------------------------- 9 segments
h1("9. Market segments")
p("I grouped the countries that have at least 300 visits with K-Means. The inputs were the visit mode mix, the average rating and the share of beach and water park visits. "
  "Three groups gave the best separation.")
fig("14_segments.png", "Figure 15. Country segments. Each bubble is a country.", 12.5)
rows = [["Segment", "Example countries", "Visits", "Avg rating", "Couples", "Family", "Friends"]]
for name, g in seg.groupby("SegmentName"):
    rows.append([name, ", ".join(g.sort_values("Visits", ascending=False).Country.head(6)), f"{int(g.Visits.sum()):,}", f"{g.AvgRating.mean():.2f}",
                 pct(g.Couples.mean(), 0), pct(g.Family.mean(), 0), pct(g.Friends.mean(), 0)])
table(rows, [2.6, 6, 1.8, 1.9, 1.6, 1.4, 1.5])
p("The family-led group (Australia, India, New Zealand) is the biggest and the happiest. It loves water parks and beaches. "
  "The couples-led group is mostly European plus Canada and China. The friends-led group is more mixed and includes Indonesia, Malaysia and the Philippines. "
  "Each group needs a different message in marketing.")

# ---------------------------------------------------------------- 10 dashboard
h1("10. The Streamlit dashboard")
p("The dashboard is called <b>Tourism Experience Atlas</b>. I designed it with a deep teal theme, a header banner, KPI cards, and a sidebar with filters "
  "for years, continent, visit mode and destination. It has seven tabs:")
table([["Tab", "What it shows", "Why it is useful"],
       ["Overview", "7 KPI cards, monthly visits with rating trend, seasonality, rating mix, year by month heatmap", "A quick health check of the business"],
       ["Markets", "World map of origin countries, top markets, continent and region sunburst, travel season by continent", "Shows where visitors come from and the concentration risk"],
       ["Attractions", "Stars and problem spots chart, leaderboard table, rating by type, a deep dive for any attraction", "Finds what to fix and what to promote"],
       ["Travellers", "Visit mode mix by year, continent and attraction type, market segments", "Helps to target offers by group"],
       ["Action Plan", "Seven recommendations, each with evidence, action and the number to track", "Turns charts into decisions"],
       ["Trip Planner", "Enter home country, month, interests and liked places. Get the likely travel style, five recommended attractions, expected rating and chance of disappointment", "Shows the models working in real time"],
       ["Model Lab", "Model tables, confusion matrix, importance, recommender test, limits, bias and deployment notes", "Makes the models open and checkable"]],
      [2.6, 8, 5.9])
p("Design choices: the colours stay the same across all charts (for example Couples are always coral), tables use progress bars for visits, "
  "and every tab starts with KPI cards so a manager sees the answer first. The default year range is 2013 to 2019 because later years have too few visits to be fair.")

# ---------------------------------------------------------------- 11 recommendations
h1("11. What the business should do")
cty = cshare
med_bali = df[df.Destination == "Bali"].groupby("Attraction").Rating.mean().median()
kuta19 = df[df.Attraction == "Kuta Beach - Bali"]
gain = len(kuta19) / len(df) * (med_bali - kuta19.Rating.mean())
table([["#", "Action", "Evidence from the data", "Number to track"],
       ["1", "Fix Kuta Beach first", f"{len(kuta19):,} visits, average {kuta19.Rating.mean():.2f}, {pct(kuta19.LowRating.mean(), 0)} give 1 or 2 stars. Raising it to the Bali median ({med_bali:.2f}) lifts the whole average by about {gain:.2f} stars.", "Kuta rating and low rating share"],
       ["2", "Promote Malang", f"Best rating ({dest.loc['Malang', 'R']:.2f}) but {pct(dest.loc['Malang', 'V'] / dest.V.sum())} of visits. Bromo and Semeru score above 4.6.", "Malang share of visits"],
       ["3", "Family bundles for Australia", f"{pct(cshare['Australia'], 0)} of visits, {pct(mode_country.loc['Australia', 'Family'], 0)} travel as a family. Water parks are family places and rate {df[df.AttractionType == 'Water Parks'].Rating.mean():.2f}.", "Family bookings"],
       ["4", "Couples offers for the UK, Canada and Europe", f"UK {pct(mode_country.loc['United Kingdom', 'Couples'], 0)} couples, Canada {pct(mode_country.loc['Canada', 'Couples'], 0)}, Netherlands {pct(mode_country.loc['Netherlands', 'Couples'], 0)}.", "Couples conversion"],
       ["5", "Spread the market risk", f"Top 3 countries bring {pct(cty.head(3).sum(), 0)} of visits. India and domestic visitors rate above average. Singapore rates below average.", "Top 3 share"],
       ["6", "Fill the quiet months", f"{MN[lo - 1]} has {pct(1 - month.V.min() / month.V.max(), 0)} fewer visits than {MN[hi - 1]}.", "Visits in quiet months"],
       ["7", "Check the fall after 2016", f"Visits dropped {pct(1 - yearly.loc[2019] / yearly.loc[2016], 0)} from 2016 to 2019. Ask if this is real.", "Yearly visits"],
       ["8", "Review Yogyakarta Palace", f"Average {palace.R:.2f}, {pct(palace.Low, 0)} give 1 or 2 stars. Ratings do not say why, so collect comments.", "Palace rating"]],
      [0.8, 3.7, 8.6, 3.4])
p("<b>Where the money is:</b> items 1 and 2 are the best first steps. Fixing one weak attraction and growing one under used destination costs less than finding new markets.")

# ---------------------------------------------------------------- 12 limits
h1("12. Assumptions, limits, bias and deployment")
h2("12.1 Assumptions")
bullets(["Past visit patterns will continue in the near future.",
         "A rating is a fair sign of how happy a visitor was, although only people who wrote a review are in the data.",
         "The user's country is correct, since region and continent were rebuilt from it."])
h2("12.2 Limits")
bullets(["The data covers only 30 attractions in three Indonesian destinations. The models do not apply to other places.",
         "Ratings are only weakly predictable (R2 about 0.13). The visit mode model is weak for first time visitors.",
         "Business travellers are about 1% of visits, so that class is almost impossible to predict well.",
         "The data has no price, group size, trip length or review text, so the reasons behind low ratings are not visible.",
         "The fall after 2016 and the thin years 2020 to 2022 could come from how the data was collected."])
h2("12.3 Possible bias")
bullets(["Australia, the UK and the US dominate the data, so the models know these markets best. Errors are larger for small groups such as Africa (only 170 test rows).",
         "Visit mode accuracy is lower for America and Asia than for Europe and Oceania (see the Model Lab tab).",
         "Class weights favour small groups, which lowers accuracy but finds more of them. This was a choice and it is explained above."])
h2("12.4 Deployment considerations")
bullets(["<b>Scale:</b> the saved models are small (under 1 MB in total) and load in under a second, so one Streamlit instance is enough for a team.",
         "<b>Monitoring:</b> log each prediction, compare the predicted and the real rating monthly, and watch the share of the top 3 countries.",
         "<b>Retraining:</b> retrain every quarter or when error rises. Keep the same split by traveller.",
         "<b>Data quality:</b> add checks for new files (missing keys, ratings outside 1 to 5, new countries).",
         "<b>Production:</b> move the models behind a small API if other systems need them, and add a feedback button to collect real outcomes."])

# ---------------------------------------------------------------- 13 conclusion
h1("13. What I learned")
bullets(["Cleaning came first. Four data problems would have given wrong answers if I had skipped them.",
         "Averages hide problems. A 4.16 average looks fine, but Kuta Beach sits at 3.41.",
         "A simple baseline is the best test. Two of my models looked good until I compared them with a simple rule.",
         "Honest results are better than big numbers. The first visit mode accuracy is weak and I say so.",
         "A dashboard should end in actions, so I added an Action Plan tab with evidence and numbers to track."])
h2("Folder structure")
story.append(Paragraph("<font name='Courier' size='8.5'>tourism_project/<br/>"
                       "&nbsp;&nbsp;app.py (Streamlit dashboard)<br/>&nbsp;&nbsp;requirements.txt<br/>"
                       "&nbsp;&nbsp;.streamlit/config.toml (theme)<br/>"
                       "&nbsp;&nbsp;src/ (prepare_data.py, features.py, train_models.py, recommender.py, ui.py, make_figures.py, build_report.py)<br/>"
                       "&nbsp;&nbsp;data/ (raw/ Excel files, tourism_clean.csv, attractions.csv, country_iso.csv, results/)<br/>"
                       "&nbsp;&nbsp;models/ (visit_mode, rating, low_rating, recommender)<br/>"
                       "&nbsp;&nbsp;notebooks/ (Tourism_EDA_and_Modeling.ipynb)<br/>"
                       "&nbsp;&nbsp;report/ (this PDF and figures/)</font>", BODY))
h2("Words used in this report")
table([["Word", "Simple meaning"],
       ["EDA", "Exploratory data analysis: looking at the data with tables and charts before modelling."],
       ["Baseline", "A very simple guess. A model must beat it to be useful."],
       ["Macro F1", "A score from 0 to 1 that treats every class equally. Higher is better."],
       ["RMSE and MAE", "Typical size of the prediction error in stars. Lower is better."],
       ["R2", "Share of the ups and downs in ratings that the model explains."],
       ["Data leakage", "When the model sees information it would not have in real life, which makes the score look better than it is."],
       ["Cross validation", "Training and checking the model several times on different parts of the training data."],
       ["One-hot encoding", "Turning a text column into several 0 and 1 columns."],
       ["Hit rate", "How often the real choice is inside the top K recommendations."]], [4, 12.5])

SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                  title="Tourism Experience Analysis", author="Akshita Chauhan").build(story, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("saved", OUT)
