"""Feature building shared by the notebook, the training script and the app."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "tourism_clean.csv"

CLS_CAT = ["Continent", "Region", "Country", "Attraction", "AttractionType", "Destination", "PrevMode"]
REG_CAT = CLS_CAT + ["VisitMode"]
NUM_COLS = ["MonthSin", "MonthCos", "IsDomestic", "VisitNumber", "AttrPopularity", "HasHistory", "PrevAvgRating"]


def load_master():
    return pd.read_csv(DATA_FILE, parse_dates=["VisitDate"])


def add_features(df):
    """Create model features. History columns only look at earlier visits of the same user."""
    df = df.sort_values(["UserId", "VisitDate", "TransactionId"]).copy()
    g = df.groupby("UserId")
    df["PrevMode"] = g["VisitMode"].shift(1).fillna("None")
    prev_sum = g["Rating"].cumsum() - df["Rating"]
    df["HasHistory"] = (df["VisitNumber"] > 1).astype(int)
    df["PrevAvgRating"] = np.where(df["HasHistory"] == 1, prev_sum / (df["VisitNumber"] - 1).clip(lower=1), np.nan)
    df["MonthSin"] = np.sin(2 * np.pi * df["VisitMonth"] / 12)
    df["MonthCos"] = np.cos(2 * np.pi * df["VisitMonth"] / 12)
    return df.sort_index()


def split_by_user(df, test_size=0.2, seed=42):
    """Split so that one traveller never appears in both train and test."""
    train_idx, test_idx = next(GroupShuffleSplit(1, test_size=test_size, random_state=seed).split(df, groups=df["UserId"]))
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def popularity_map(train_df):
    """Log visit count per attraction, learned from training rows only."""
    return np.log1p(train_df["Attraction"].value_counts()).to_dict()


def add_popularity(df, pop_map):
    df = df.copy()
    df["AttrPopularity"] = df["Attraction"].map(pop_map).fillna(0)
    return df


def make_preprocessor(cat_cols, scale=False):
    """One-hot for text columns and median fill for numbers. Rare categories are grouped together."""
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100, sparse_output=False)
    num_steps = [("fill", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([("cat", cat, cat_cols), ("num", Pipeline(num_steps), NUM_COLS)])
