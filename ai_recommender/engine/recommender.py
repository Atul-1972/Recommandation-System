"""
AI Recommendation Engine
Uses TF-IDF vectorization + cosine similarity for content-based filtering.
Also supports Jaccard similarity and a weighted scoring fallback.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import ast
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'movies.csv')


class RecommendationEngine:
    def __init__(self, data_path: str = DATA_PATH):
        self.df = pd.read_csv(data_path)
        self._preprocess()
        self._build_tfidf_matrix()
        self.user_ratings: dict[int, float] = {}   # {movie_id: rating}

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------
    def _preprocess(self):
        """Clean and engineer features."""
        self.df['genres_clean'] = self.df['genres'].str.replace(',', ' ').str.lower()
        self.df['tags_clean']   = self.df['tags'].str.replace(',', ' ').str.lower()
        self.df['combined']     = (
            self.df['genres_clean'] + ' ' + self.df['tags_clean'] + ' ' +
            self.df['title'].str.lower()
        )
        # Normalise popularity score
        scaler = MinMaxScaler()
        self.df['popularity'] = scaler.fit_transform(self.df[['votes']]).flatten()

    def _build_tfidf_matrix(self):
        """Vectorise the combined text feature."""
        self.vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['combined'])

    # ------------------------------------------------------------------
    # Similarity helpers
    # ------------------------------------------------------------------
    def _cosine_score(self, query_vec) -> np.ndarray:
        return cosine_similarity(query_vec, self.tfidf_matrix).flatten()

    def _jaccard_score(self, user_tokens: set) -> np.ndarray:
        scores = []
        for _, row in self.df.iterrows():
            item_tokens = set(row['combined'].split())
            intersection = len(user_tokens & item_tokens)
            union = len(user_tokens | item_tokens)
            scores.append(intersection / union if union else 0)
        return np.array(scores)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get_all_genres(self) -> list[str]:
        genres = set()
        for g in self.df['genres'].dropna():
            for genre in g.split(','):
                genres.add(genre.strip())
        return sorted(genres)

    def get_all_tags(self) -> list[str]:
        tags = set()
        for t in self.df['tags'].dropna():
            for tag in t.split(','):
                tags.add(tag.strip())
        return sorted(tags)

    def recommend(
        self,
        selected_genres: list[str],
        selected_tags: list[str],
        min_rating: float = 0.0,
        min_year: int = 1900,
        max_year: int = 2030,
        method: str = 'cosine',   # 'cosine' | 'jaccard' | 'hybrid'
        top_n: int = 10,
    ) -> pd.DataFrame:
        """
        Generate top-N recommendations.

        Parameters
        ----------
        selected_genres : list of genre strings
        selected_tags   : list of tag strings
        min_rating      : minimum IMDb rating filter
        min_year / max_year : year range filter
        method          : similarity algorithm
        top_n           : number of results
        """
        # Build query string from user preferences
        query = ' '.join(selected_genres + selected_tags).lower()
        if not query.strip():
            query = 'drama action'   # sensible default

        # --- Compute similarity ---
        query_vec = self.vectorizer.transform([query])

        if method == 'cosine':
            sim_scores = self._cosine_score(query_vec)
        elif method == 'jaccard':
            user_tokens = set(query.split())
            sim_scores = self._jaccard_score(user_tokens)
        else:   # hybrid
            cosine_s  = self._cosine_score(query_vec)
            user_tokens = set(query.split())
            jaccard_s = self._jaccard_score(user_tokens)
            sim_scores = 0.7 * cosine_s + 0.3 * jaccard_s

        result = self.df.copy()
        result['similarity'] = sim_scores

        # Boost by normalised IMDb rating
        rating_norm = (result['rating'] - result['rating'].min()) / (
            result['rating'].max() - result['rating'].min() + 1e-9
        )
        result['score'] = 0.75 * result['similarity'] + 0.15 * rating_norm + 0.10 * result['popularity']

        # Apply user feedback boost
        for movie_id, user_rating in self.user_ratings.items():
            mask = result['id'] == movie_id
            if mask.any():
                boost = (user_rating - 3) * 0.05   # -0.1 to +0.1
                result.loc[mask, 'score'] += boost

        # Filters
        result = result[result['rating'] >= min_rating]
        result = result[result['year'].between(min_year, max_year)]

        result = result.sort_values('score', ascending=False).head(top_n)
        result['similarity_pct'] = (result['similarity'] * 100).round(1)
        result['score_pct']      = (result['score'] * 100).round(1)

        return result[['id', 'title', 'genres', 'tags', 'year', 'rating', 'similarity_pct', 'score_pct']].reset_index(drop=True)

    def add_rating(self, movie_id: int, rating: float):
        """Store a user rating (1–5) for a movie."""
        self.user_ratings[movie_id] = float(rating)

    def get_movie_by_id(self, movie_id: int) -> pd.Series | None:
        row = self.df[self.df['id'] == movie_id]
        return row.iloc[0] if not row.empty else None

    def get_stats(self) -> dict:
        return {
            'total_movies': len(self.df),
            'genres': len(self.get_all_genres()),
            'year_range': f"{self.df['year'].min()} – {self.df['year'].max()}",
            'avg_rating': round(self.df['rating'].mean(), 2),
        }
