import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class FoodRecommender:
    def __init__(self, food_df: pd.DataFrame):
        self.food_df = food_df.fillna("")
        self.food_df["combined_text"] = (
            self.food_df["TranslatedRecipeName"].astype(str) + " " +
            self.food_df["Ingredients"].astype(str) + " " +
            self.food_df["Cuisine"].astype(str) + " " +
            self.food_df["Diet"].astype(str)
        )
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.food_matrix = self.vectorizer.fit_transform(self.food_df["combined_text"])

    def recommend_foods(self, query: str, top_k: int = 5):
        query_vec = self.vectorizer.transform([query])
        sim_scores = cosine_similarity(query_vec, self.food_matrix).flatten()
        top_indices = sim_scores.argsort()[-top_k:][::-1]
        results = self.food_df.iloc[top_indices][
            ["TranslatedRecipeName", "Diet", "Cuisine", "Ingredients"]
        ]
        return results.to_dict(orient="records")

