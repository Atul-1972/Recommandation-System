# 🎬 AI Movie Recommendation System (Similarity-Based)

A content-based movie recommendation engine built with Python, scikit-learn, and Streamlit — no deep learning required.

---

## 📌 Problem Statement

Users are overwhelmed by the vast number of movies available. They need a smart, personalised filter that understands their taste and surfaces the most relevant titles — without requiring a massive user-behaviour dataset or neural network.

---

## 💡 Solution Approach

This system uses **content-based filtering**: it matches a user's stated preferences (genres + thematic keywords) against a rich movie dataset by computing textual similarity. Three algorithms are available:

| Algorithm | How it works |
|-----------|-------------|
| **Cosine Similarity** (default) | TF-IDF vectors of movie attributes vs. user query; measures angle between vectors |
| **Jaccard Index** | Set overlap between user keywords and movie token bag |
| **Hybrid** | Weighted blend: 70 % cosine + 30 % Jaccard |

The final score blends similarity (75 %), IMDb rating (15 %), and popularity (10 %), with an optional boost from user feedback ratings.

---

## 🗂 Project Structure

```
ai_recommender/
│
├── app.py                  # Streamlit UI (entry point)
├── requirements.txt
├── README.md
│
├── data/
│   └── movies.csv          # 40-movie dataset (genre, tags, year, rating, votes)
│
└── engine/
    ├── __init__.py
    └── recommender.py      # Core recommendation logic
```

---

## ⚙️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11+ |
| Data handling | Pandas, NumPy |
| Similarity | scikit-learn (TF-IDF, cosine_similarity), custom Jaccard |
| UI | Streamlit |
| Styling | Streamlit + custom CSS (dark theme) |

---

## 🚀 Installation & Running

### 1 — Clone / download the project

```bash
# If using git
git clone <your-repo-url>
cd ai_recommender

# Or just unzip and cd in
```

### 2 — Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Run the app

```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

---

## 🎯 How It Works

```
User selects genres + keywords
        │
        ▼
Query string is built: "Action Drama sci-fi space"
        │
        ▼
TF-IDF vectorizer transforms query → sparse vector
        │
        ▼
Cosine similarity computed against all movie vectors
        │
        ▼
Filters applied (min rating, year range)
        │
        ▼
Final score = 0.75×sim + 0.15×rating_norm + 0.10×popularity
        │
        ▼
Top-N results displayed as cards + table
        │
        ▼
User rates movies → boosts/penalises future scores
```

---

## ✨ Features

- **Multi-select genre + keyword input** for expressive preference capture
- **Three similarity algorithms** switchable at runtime
- **IMDb rating + popularity** blended into the final score
- **Year & rating filters** to narrow results
- **Card view** with visual match score bars
- **Table view** with CSV download
- **User rating system** (1–5 stars) that adjusts future recommendations in-session

---

## 🔮 Future Improvements

1. **Collaborative filtering** — factor in what similar users liked (requires user accounts + rating DB)
2. **Persistent user profiles** — store ratings in SQLite / PostgreSQL so preferences survive sessions
3. **Larger dataset** — integrate with TMDB API or MovieLens 25 M dataset
4. **Embeddings** — swap TF-IDF for sentence-transformers for richer semantic matching
5. **Explanation UI** — show *why* each movie was recommended ("because you liked Sci-Fi + space")
6. **Watch-list** — let users save recommendations and mark as watched
7. **Deploy** — one-click deploy to Streamlit Community Cloud or Hugging Face Spaces
8. **A/B testing** — measure which algorithm produces higher user satisfaction

---

## 📄 License

MIT — free to use, modify, and distribute.
