"""Attraction recommender: traveller profile + co-visit history + content + quality."""
import numpy as np
import pandas as pd

WEIGHTS = {"profile": 1.0, "history": 0.3, "quality": 0.2, "content": 0.1}


def user_item_matrix(df):
    """One row per user, one column per attraction, value is the mean rating."""
    return df.groupby(["UserId", "Attraction"])["Rating"].mean().unstack()


def bayes_quality(df, strength=30):
    """Average rating pulled towards the overall mean so tiny attractions are not over-rated."""
    g = df.groupby("Attraction")["Rating"].agg(["sum", "count"])
    return (g["sum"] + strength * df["Rating"].mean()) / (g["count"] + strength)


def content_similarity(attractions):
    """Two attractions are similar when they share a type and a destination."""
    feats = pd.get_dummies(attractions.set_index("Attraction")[["AttractionType", "Destination"]]).astype(float)
    x = feats.values / np.linalg.norm(feats.values, axis=1, keepdims=True)
    return pd.DataFrame(x @ x.T, index=feats.index, columns=feats.index)


def covisit_similarity(matrix):
    """Cosine similarity of who visited what. Users who visited both attractions create the link."""
    b = matrix.notna().astype(float).values
    co = b.T @ b
    norm = np.sqrt(np.diag(co))
    sim = co / np.outer(norm, norm)
    np.fill_diagonal(sim, 0)
    return pd.DataFrame(sim, index=matrix.columns, columns=matrix.columns)


def zscore(s):
    return (s - s.mean()) / (s.std() + 1e-9)


class AttractionRecommender:
    def fit(self, df, attractions):
        self.items = sorted(df["Attraction"].unique())
        self.meta = attractions.set_index("Attraction").reindex(self.items)
        matrix = user_item_matrix(df)[self.items]
        self.covisit = covisit_similarity(matrix)
        self.content = content_similarity(attractions).reindex(index=self.items, columns=self.items)
        self.quality = bayes_quality(df).reindex(self.items)
        self.popularity = df["Attraction"].value_counts(normalize=True).reindex(self.items)
        self.mode_continent = pd.crosstab([df["VisitMode"], df["Continent"]], df["Attraction"]).reindex(columns=self.items, fill_value=0)
        self.mode_country = pd.crosstab([df["VisitMode"], df["Country"]], df["Attraction"]).reindex(columns=self.items, fill_value=0)
        self.country_continent = df.drop_duplicates("Country").set_index("Country")["Continent"].to_dict()
        self.mode_only = pd.crosstab(df["VisitMode"], df["Attraction"]).reindex(columns=self.items, fill_value=0)
        return self

    @staticmethod
    def _shrink(counts_row, prior, strength=50):
        """Blend a group's visit shares with a broader prior. Small groups lean on the prior."""
        return (counts_row + strength * prior) / (counts_row.sum() + strength)

    def profile_probability(self, country=None, mode=None):
        """P(attraction | visit mode, country) with fallbacks to continent and then to everyone."""
        p = self.popularity.values.copy()
        continent = self.country_continent.get(country)
        if mode in self.mode_only.index:
            p = self._shrink(self.mode_only.loc[mode].values, p)
            if (mode, continent) in self.mode_continent.index:
                p = self._shrink(self.mode_continent.loc[(mode, continent)].values, p)
            if (mode, country) in self.mode_country.index:
                p = self._shrink(self.mode_country.loc[(mode, country)].values, p)
        return pd.Series(p, index=self.items)

    def recommend(self, country=None, mode=None, liked=None, type_pref=None, destination=None, k=5):
        """liked is a dict {attraction: rating}. Returns the top k attractions with simple reasons."""
        liked = {a: r for a, r in (liked or {}).items() if a in self.items}
        score = WEIGHTS["profile"] * zscore(np.log(self.profile_probability(country, mode)))
        score = score + WEIGHTS["quality"] * zscore(self.quality)
        if liked:
            history = sum((r - 2.5) * self.covisit[a] for a, r in liked.items())
            taste = sum((r - 2.5) * self.content[a] for a, r in liked.items())
            score = score + WEIGHTS["history"] * zscore(history) + WEIGHTS["content"] * zscore(taste)
        if type_pref:
            score = score + 1.0 * (self.meta["AttractionType"] == type_pref)
        if destination:
            score = score + 1.0 * (self.meta["Destination"] == destination)
        score = score.drop([a for a in liked if a in score.index]).sort_values(ascending=False).head(k)
        out = self.meta.loc[score.index, ["AttractionType", "Destination"]].copy()
        out["Score"] = score.round(2)
        out["AvgRating"] = self.meta.loc[score.index, "AvgRating"].round(2)
        out["Visits"] = self.meta.loc[score.index, "Visits"]
        out["Why"] = [self._reason(a, mode, country, liked, type_pref, destination) for a in score.index]
        return out.reset_index()

    def _reason(self, attraction, mode, country, liked, type_pref, destination):
        reasons = []
        if mode and self.profile_probability(country, mode)[attraction] > self.popularity[attraction] * 1.15:
            reasons.append(f"popular with {mode.lower()} travellers like you")
        if liked and self.covisit.loc[attraction, list(liked)].max() > 0.3:
            reasons.append("often visited with places you liked")
        if type_pref and self.meta.loc[attraction, "AttractionType"] == type_pref:
            reasons.append(f"matches your interest in {type_pref.lower()}")
        if destination and self.meta.loc[attraction, "Destination"] == destination:
            reasons.append(f"located in {destination}")
        if self.meta.loc[attraction, "AvgRating"] >= 4.4:
            reasons.append("very high visitor rating")
        return "; ".join(reasons) if reasons else "well rated and widely visited"
