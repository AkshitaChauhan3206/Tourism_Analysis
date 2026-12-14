"""Step 2: train, compare and save all models. Results are saved for the dashboard and the report."""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_recall_fscore_support, r2_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import (CLS_CAT, NUM_COLS, REG_CAT, ROOT, add_features, add_popularity, load_master,
                          make_preprocessor, popularity_map, split_by_user)
from src.recommender import AttractionRecommender, bayes_quality, covisit_similarity, user_item_matrix

warnings.filterwarnings("ignore")
RESULTS = ROOT / "data" / "results"
MODELS = ROOT / "models"
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)
SEED = 42


def cv_scores(pipe, X, y, groups, scorer, folds=3):
    """Cross validation on the training users only. Test data is never touched here."""
    scores = []
    for tr, va in GroupKFold(folds).split(X, y, groups):
        pipe.fit(X.iloc[tr], y.iloc[tr])
        scores.append(scorer(y.iloc[va], pipe.predict(X.iloc[va])))
    return float(np.mean(scores))


def grouped_importance(pipe, X, y, scoring, cols):
    """Permutation importance: how much the score drops when one input column is shuffled."""
    r = permutation_importance(pipe, X, y, scoring=scoring, n_repeats=3, random_state=SEED, n_jobs=1)
    return pd.DataFrame({"Feature": cols, "Importance": r.importances_mean}).sort_values("Importance", ascending=False)


def run_classification(train, test):
    cols = CLS_CAT + NUM_COLS
    Xtr, ytr, Xte, yte = train[cols], train["VisitMode"], test[cols], test["VisitMode"]
    classes = sorted(ytr.unique())
    models = {
        "Majority Baseline": (DummyClassifier(strategy="most_frequent"), False),
        "Logistic Regression": (LogisticRegression(max_iter=500, C=0.3, class_weight="balanced"), True),
        "Random Forest": (RandomForestClassifier(200, min_samples_leaf=8, max_features=0.3, class_weight="balanced_subsample", random_state=SEED), False),
        "LightGBM": (LGBMClassifier(n_estimators=120, learning_rate=0.06, num_leaves=15, min_child_samples=40, class_weight="balanced", n_jobs=1, verbose=-1, random_state=SEED), False),
        "XGBoost": (XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=4, tree_method="hist", random_state=SEED), False),
    }
    rows, fitted = [], {}
    for name, (model, scale) in models.items():
        pipe = Pipeline([("prep", make_preprocessor(CLS_CAT, scale)), ("model", model)])
        enc = {c: i for i, c in enumerate(classes)}
        if name == "XGBoost":
            ytr_fit, yte_cmp = ytr.map(enc), yte
            weights = ytr.map(len(ytr) / (len(classes) * ytr.value_counts())).values
            cv = np.mean([f1_score(ytr.iloc[va], pd.Series(classes)[pipe.fit(Xtr.iloc[t], ytr_fit.iloc[t], model__sample_weight=weights[t]).predict(Xtr.iloc[va])].values, average="macro")
                          for t, va in GroupKFold(3).split(Xtr, ytr, train["UserId"])])
            pipe.fit(Xtr, ytr_fit, model__sample_weight=weights)
            pred = pd.Series(classes)[pipe.predict(Xte)].values
        else:
            cv = cv_scores(pipe, Xtr, ytr, train["UserId"], lambda a, b: f1_score(a, b, average="macro"))
            pipe.fit(Xtr, ytr)
            pred = pipe.predict(Xte)
        p, r, f, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
        rows.append({"Model": name, "CV Macro F1": cv, "Accuracy": accuracy_score(yte, pred), "Precision": p, "Recall": r,
                     "Macro F1": f, "Weighted F1": f1_score(yte, pred, average="weighted")})
        fitted[name] = (pipe, pred)
        print("classification", rows[-1], flush=True)
    table = pd.DataFrame(rows).round(4)
    table.to_csv(RESULTS / "classification_models.csv", index=False)
    best = table.iloc[1:].sort_values("CV Macro F1", ascending=False).iloc[0]["Model"]
    pipe, pred = fitted[best]
    report = pd.DataFrame(precision_recall_fscore_support(yte, pred, labels=classes, zero_division=0),
                          index=["Precision", "Recall", "F1", "Support"], columns=classes).T.round(3)
    report.to_csv(RESULTS / "classification_per_class.csv")
    pd.DataFrame(confusion_matrix(yte, pred, labels=classes), index=classes, columns=classes).to_csv(RESULTS / "confusion_matrix.csv")
    imp = grouped_importance(pipe, Xte, yte.map(enc) if best == "XGBoost" else yte, "f1_macro" if best != "XGBoost" else None, cols) if best != "XGBoost" else None
    if imp is not None:
        imp.to_csv(RESULTS / "classification_importance.csv", index=False)
    grp = test.assign(Pred=pred, Correct=(pred == yte.values)).groupby("Continent").agg(Rows=("Correct", "size"), Accuracy=("Correct", "mean")).round(3)
    grp.to_csv(RESULTS / "classification_by_continent.csv")
    scored = test.assign(Pred=pred, Correct=(pred == yte.values))
    hist = scored.groupby("HasHistory").agg(Rows=("Correct", "size"), ModelAccuracy=("Correct", "mean"))
    hist["AlwaysCouples"] = scored.groupby("HasHistory")["VisitMode"].apply(lambda s: (s == "Couples").mean())
    hist["SameAsLastTrip"] = [np.nan, (scored.loc[scored.HasHistory == 1, "PrevMode"] == scored.loc[scored.HasHistory == 1, "VisitMode"]).mean()]
    hist = hist.round(3)
    hist.index = hist.index.map({0: "First visit", 1: "Returning traveller"})
    hist.to_csv(RESULTS / "classification_by_history.csv")
    return best, pipe, classes, table


def run_regression(train, test):
    cols = REG_CAT + NUM_COLS
    Xtr, ytr, Xte, yte = train[cols], train["Rating"], test[cols], test["Rating"]
    models = {
        "Mean Baseline": (DummyRegressor(), False),
        "Ridge Regression": (Ridge(alpha=30), True),
        "Random Forest": (RandomForestRegressor(200, min_samples_leaf=20, max_features=0.3, random_state=SEED), False),
        "LightGBM": (LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40, verbose=-1, random_state=SEED), False),
        "XGBoost": (XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, min_child_weight=20, tree_method="hist", random_state=SEED), False),
    }
    rmse = lambda a, b: mean_squared_error(a, b) ** 0.5
    rows, fitted = [], {}
    for name, (model, scale) in models.items():
        pipe = Pipeline([("prep", make_preprocessor(REG_CAT, scale)), ("model", model)])
        cv = cv_scores(pipe, Xtr, ytr, train["UserId"], rmse)
        pipe.fit(Xtr, ytr)
        pred = np.clip(pipe.predict(Xte), 1, 5)
        rows.append({"Model": name, "CV RMSE": cv, "RMSE": rmse(yte, pred), "MAE": mean_absolute_error(yte, pred),
                     "R2": r2_score(yte, pred), "Within 1 Star": float((np.abs(pred - yte) <= 1).mean())})
        fitted[name] = (pipe, pred)
        print("regression", rows[-1], flush=True)
    table = pd.DataFrame(rows).round(4)
    table.to_csv(RESULTS / "regression_models.csv", index=False)
    best = table.iloc[1:].sort_values("CV RMSE").iloc[0]["Model"]
    pipe, pred = fitted[best]
    grouped_importance(pipe, Xte, yte, "neg_root_mean_squared_error", cols).to_csv(RESULTS / "regression_importance.csv", index=False)
    grp = test.assign(Error=np.abs(pred - yte.values)).groupby("Continent").agg(Rows=("Error", "size"), MAE=("Error", "mean")).round(3)
    grp.to_csv(RESULTS / "regression_by_continent.csv")
    pd.DataFrame({"Actual": yte.values, "Predicted": pred}).sample(2000, random_state=SEED).to_csv(RESULTS / "regression_actual_vs_pred.csv", index=False)
    return best, pipe, table


def run_low_rating_risk(train, test):
    """Extra model: chance that a visitor gives 1 or 2 stars."""
    cols = REG_CAT + NUM_COLS
    pipe = Pipeline([("prep", make_preprocessor(REG_CAT)), ("model", LGBMClassifier(
        n_estimators=250, learning_rate=0.03, num_leaves=15, min_child_samples=40, class_weight="balanced", verbose=-1, random_state=SEED))])
    pipe.fit(train[cols], train["LowRating"])
    prob = pipe.predict_proba(test[cols])[:, 1]
    metrics = {"ROC AUC": roc_auc_score(test["LowRating"], prob), "PR AUC": average_precision_score(test["LowRating"], prob),
               "Base Rate": float(test["LowRating"].mean())}
    top = test.assign(Prob=prob).sort_values("Prob", ascending=False).head(int(len(test) * 0.2))
    metrics["Low ratings caught in top 20% risk"] = float(top["LowRating"].sum() / test["LowRating"].sum())
    print("low rating risk", metrics, flush=True)
    return pipe, {k: round(float(v), 4) for k, v in metrics.items()}


def run_recommender(train, test, attractions):
    """Two tests: new travellers (profile only) and returning travellers (history). Both compared with popularity."""
    rec = AttractionRecommender().fit(train, attractions)
    items = rec.items
    ix = {a: i for i, a in enumerate(items)}
    first = test.sort_values(["VisitDate", "TransactionId"]).groupby("UserId").head(1)
    tgt = first["Attraction"].map(ix).values

    def metrics(score, k):
        top = (-score).argsort(1)[:, :k]
        hit = top == tgt[:, None]
        return float(hit.any(1).mean()), float(np.where(hit.any(1), 1 / (hit.argmax(1) + 1), 0).mean())

    pop = np.tile(rec.popularity.values, (len(first), 1))
    prof = np.vstack([rec.profile_probability(c, m).values for c, m in zip(first["Country"], first["VisitMode"])])
    rows = []
    for k in (3, 5):
        for name, s in [("Popularity", pop), ("Profile (mode + country)", prof)]:
            h, m = metrics(s, k)
            rows.append({"Test": "New travellers", "Method": name, "K": k, "Hit Rate": h, "MRR": m})

    # returning travellers: hide the latest liked attraction of users with at least 2 different attractions
    full = pd.concat([train, test]).sort_values(["VisitDate", "TransactionId"])
    n_items = full.groupby("UserId")["Attraction"].nunique()
    last = full.groupby(["UserId", "Attraction"]).tail(1)
    cand = last[last["UserId"].isin(n_items[n_items >= 2].index) & (last["Rating"] >= 4)].sort_values("VisitDate").groupby("UserId").tail(1)
    hidden = full.set_index(["UserId", "Attraction"]).index.isin(list(zip(cand["UserId"], cand["Attraction"])))
    base = full[~hidden]
    rec2 = AttractionRecommender().fit(base, attractions)
    hist = user_item_matrix(base)[items].reindex(cand["UserId"]).values
    seen = ~np.isnan(hist)
    centred = np.where(seen, hist - 2.5, 0.0)
    z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)
    zp = np.log(rec2.popularity.values)
    zp = (zp - zp.mean()) / zp.std()
    zq = ((rec2.quality - rec2.quality.mean()) / rec2.quality.std()).values
    tgt = cand["Attraction"].map(ix).values
    hybrid = zp[None, :] + 0.3 * z(centred @ rec2.covisit.values) + 0.2 * zq[None, :] + 0.1 * z(centred @ rec2.content.values)
    for k in (3, 5):
        for name, s in [("Popularity", np.tile(zp, (len(cand), 1))), ("Hybrid (popularity + history)", hybrid)]:
            s = np.where(seen, -1e9, s)
            h, m = metrics(s, k)
            rows.append({"Test": "Returning travellers", "Method": name, "K": k, "Hit Rate": h, "MRR": m})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(RESULTS / "recommender_eval.csv", index=False)
    print(table, flush=True)

    # rating prediction by item-based collaborative filtering compared with the attraction average
    sim = covisit_similarity(user_item_matrix(base)[items])
    q = bayes_quality(base).reindex(items)
    r_true = cand["Rating"].values
    devs = np.where(seen, hist - q.values[None, :], 0.0)
    w = sim.values[tgt]
    cf = q.values[tgt] + (w * devs).sum(1) / (np.abs(w * seen).sum(1) + 0.5)
    rating_cmp = {"Attraction average RMSE": float(mean_squared_error(r_true, q.values[tgt]) ** 0.5),
                  "Collaborative filtering RMSE": float(mean_squared_error(r_true, np.clip(cf, 1, 5)) ** 0.5)}
    json.dump(rating_cmp, open(RESULTS / "recommender_rating_rmse.json", "w"), indent=2)
    print(rating_cmp, flush=True)
    return AttractionRecommender().fit(full, attractions)


def run_segments(df):
    """Group origin countries by how their travellers behave."""
    big = df["Country"].value_counts()
    big = big[big >= 300].index
    sub = df[df["Country"].isin(big)]
    prof = pd.crosstab(sub["Country"], sub["VisitMode"], normalize="index")
    prof["AvgRating"] = sub.groupby("Country")["Rating"].mean()
    prof["Visits"] = sub.groupby("Country").size()
    prof["BeachShare"] = sub.assign(b=sub["AttractionType"].eq("Beaches")).groupby("Country")["b"].mean()
    prof["WaterParkShare"] = sub.assign(b=sub["AttractionType"].eq("Water Parks")).groupby("Country")["b"].mean()
    X = StandardScaler().fit_transform(prof.drop(columns="Visits"))
    scores = {k: silhouette_score(X, KMeans(k, n_init=20, random_state=SEED).fit_predict(X)) for k in (2, 3, 4, 5)}
    k = max(scores, key=scores.get)
    prof["Segment"] = KMeans(k, n_init=20, random_state=SEED).fit_predict(X)
    # name each segment by the travel style where it stands out most from the average country
    labels = {"Family": "Family-led", "Couples": "Couples-led", "Friends": "Friends-led", "Solo": "Solo-led"}
    gap = prof.groupby("Segment")[list(labels)].mean() - prof[list(labels)].mean()
    names, used = {}, set()
    for seg in gap.max(axis=1).sort_values(ascending=False).index:
        trait = gap.loc[seg].drop(list(used)).idxmax()
        used.add(trait)
        names[seg] = labels[trait]
    prof["SegmentName"] = prof["Segment"].map(names)
    prof.round(3).reset_index().to_csv(RESULTS / "country_segments.csv", index=False)
    json.dump({"silhouette": {str(a): round(b, 3) for a, b in scores.items()}, "chosen_k": int(k)}, open(RESULTS / "segments_info.json", "w"))
    print("segments", scores, names, flush=True)


if __name__ == "__main__":
    master = load_master()
    attractions = pd.read_csv(ROOT / "data" / "attractions.csv")
    data = add_features(master)
    train, test = split_by_user(data)
    pop_map = popularity_map(train)
    train, test = add_popularity(train, pop_map), add_popularity(test, pop_map)
    print("train", train.shape, "test", test.shape, flush=True)

    cls_name, cls_pipe, classes, cls_table = run_classification(train, test)
    reg_name, reg_pipe, reg_table = run_regression(train, test)
    risk_pipe, risk_metrics = run_low_rating_risk(train, test)
    recommender = run_recommender(train, test, attractions)
    run_segments(master)

    joblib.dump({"pipeline": cls_pipe, "classes": classes, "pop_map": pop_map, "name": cls_name}, MODELS / "visit_mode_model.joblib", compress=3)
    joblib.dump({"pipeline": reg_pipe, "pop_map": pop_map, "name": reg_name}, MODELS / "rating_model.joblib", compress=3)
    joblib.dump({"pipeline": risk_pipe, "pop_map": pop_map}, MODELS / "low_rating_model.joblib", compress=3)
    joblib.dump(recommender, MODELS / "recommender.joblib", compress=3)
    json.dump({"classification_best": cls_name, "regression_best": reg_name, "low_rating_risk": risk_metrics,
               "train_rows": len(train), "test_rows": len(test), "train_users": int(train["UserId"].nunique()),
               "test_users": int(test["UserId"].nunique())}, open(RESULTS / "summary.json", "w"), indent=2)
    print("done", cls_name, reg_name)
