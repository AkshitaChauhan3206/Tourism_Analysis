"""Step 1: read the raw Excel files, clean them and save one master table."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)

# Item.xlsx stores city ids 1, 2, 3 but City.xlsx maps them to Cameroon cities.
# The addresses show the real places, so we map them by hand.
DESTINATION = {1: "Bali", 2: "Malang", 3: "Yogyakarta"}

# These two "countries" are really continent names (19 users).
PLACEHOLDER = {"Asia": "Unspecified Asia", "Europe": "Unspecified Europe"}


def load_tables():
    names = {"city": "City", "continent": "Continent", "country": "Country", "item": "Item",
             "mode": "Mode", "region": "Region", "trans": "Transaction", "type": "Type", "user": "User"}
    return {k: pd.read_excel(RAW / f"{v}.xlsx") for k, v in names.items()}


def clean_users(t):
    user = t["user"].copy()
    user["CityId"] = user["CityId"].fillna(0).astype(int)  # 4 missing cities become Unknown
    city = t["city"].copy()
    city["CityName"] = city["CityName"].fillna("Unknown").str.strip().str.title()
    city.loc[city["CityId"] == 0, "CityName"] = "Unknown"
    city = city.drop_duplicates("CityId")[["CityId", "CityName"]]

    # Country is the trusted column. Region and continent are rebuilt from it.
    country = t["country"].rename(columns={"RegionId": "CountryRegionId"})
    region = t["region"].rename(columns={"ContinentId": "RegionContinentId"})
    user = (user[["UserId", "ContinentId", "CountryId", "CityId"]]
            .merge(country, on="CountryId", how="left")
            .merge(region, left_on="CountryRegionId", right_on="RegionId", how="left")
            .merge(t["continent"], on="ContinentId", how="left")
            .merge(city, on="CityId", how="left"))
    user["Country"] = user["Country"].replace(PLACEHOLDER)
    user["Region"] = user["Region"].replace("-", "Unspecified")
    user["UserCity"] = user["CityName"].fillna("Unknown")
    return user[["UserId", "Continent", "Region", "Country", "UserCity"]]


def clean_items(t):
    item = t["item"].merge(t["type"], on="AttractionTypeId", how="left")
    item["Destination"] = item["AttractionCityId"].map(DESTINATION)
    item["AttractionAddress"] = item["AttractionAddress"].str.strip()
    return item[["AttractionId", "Attraction", "AttractionType", "Destination", "AttractionAddress"]]


def build_master(t):
    trans = t["trans"].drop_duplicates("TransactionId").copy()
    trans = trans[trans["Rating"].between(1, 5)]
    mode = t["mode"].rename(columns={"VisitModeId": "VisitMode", "VisitMode": "VisitModeName"})
    df = (trans.merge(mode, on="VisitMode", how="left")
               .merge(clean_items(t), on="AttractionId", how="left")
               .merge(clean_users(t), on="UserId", how="left"))
    df = df.rename(columns={"VisitMode": "VisitModeId", "VisitModeName": "VisitMode"}).drop(columns="AttractionAddress")
    df["VisitDate"] = pd.to_datetime(dict(year=df.VisitYear, month=df.VisitMonth, day=1))
    df["IsDomestic"] = (df["Country"] == "Indonesia").astype(int)
    df["Satisfied"] = (df["Rating"] >= 4).astype(int)
    df["LowRating"] = (df["Rating"] <= 2).astype(int)
    df = df.sort_values(["VisitDate", "TransactionId"]).reset_index(drop=True)
    df["VisitNumber"] = df.groupby("UserId").cumcount() + 1
    return df


def build_attraction_table(df, t):
    item = clean_items(t)
    stats = df.groupby("AttractionId").agg(Visits=("Rating", "size"), AvgRating=("Rating", "mean"),
                                           Satisfied=("Satisfied", "mean")).reset_index()
    return item.merge(stats, on="AttractionId")


MANUAL_ISO = {"Curacao": "CUW", "Turkey": "TUR", "Russia": "RUS", "Mariana Islands": "MNP", "East Timor": "TLS",
              "Palestine": "PSE", "St Martin / St Maarten": "MAF", "Grand Cayman": "CYM", "Cape Verde": "CPV"}


def build_country_iso(df):
    """ISO3 codes are needed to draw the world map. Unknown placeholders get no code."""
    import pycountry
    rows = []
    for name in sorted(df["Country"].unique()):
        code = MANUAL_ISO.get(name)
        if code is None:
            try:
                code = pycountry.countries.lookup(name).alpha_3
            except LookupError:
                code = None
        rows.append({"Country": name, "ISO3": code})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tables = load_tables()
    master = build_master(tables)
    master.to_csv(OUT / "tourism_clean.csv", index=False)
    build_attraction_table(master, tables).to_csv(OUT / "attractions.csv", index=False)
    build_country_iso(master).to_csv(OUT / "country_iso.csv", index=False)
    print(master.shape, master.isna().sum().sum(), "missing values left")
    print(master.head(3).T)
