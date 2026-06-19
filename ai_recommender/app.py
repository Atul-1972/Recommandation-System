"""
AI Movie Recommendation System — Streamlit UI
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import sys, os

sys.path.insert(0, os.path.dirname(__file__))
from engine.recommender import RecommendationEngine

# ─── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0f0f1a; color: #e0e0f0; }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
        border-right: 1px solid #2d2d5e;
    }
    
    /* Cards */
    .rec-card {
        background: linear-gradient(135deg, #1e1e3a 0%, #16213e 100%);
        border: 1px solid #2d2d5e;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        transition: border-color 0.2s;
    }
    .rec-card:hover { border-color: #6c63ff; }
    
    .rec-rank {
        font-size: 2rem;
        font-weight: 800;
        color: #6c63ff;
        line-height: 1;
    }
    .rec-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #ffffff;
        margin: 4px 0 2px;
    }
    .rec-meta { font-size: 0.82rem; color: #9090b8; }
    
    .badge {
        display: inline-block;
        background: #2d2d5e;
        color: #a0a0d0;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.75rem;
        margin: 2px 2px 2px 0;
    }
    .badge-genre { background: #1a3a5e; color: #6cc0ff; }
    
    .score-bar-bg {
        background: #2d2d5e;
        border-radius: 6px;
        height: 6px;
        width: 100%;
        margin-top: 6px;
    }
    .score-bar-fill {
        background: linear-gradient(90deg, #6c63ff, #a78bfa);
        border-radius: 6px;
        height: 6px;
    }
    
    /* Stat boxes */
    .stat-box {
        background: #1e1e3a;
        border: 1px solid #2d2d5e;
        border-radius: 10px;
        padding: 14px;
        text-align: center;
    }
    .stat-val { font-size: 1.5rem; font-weight: 800; color: #6c63ff; }
    .stat-label { font-size: 0.78rem; color: #8080a8; margin-top: 2px; }
    
    /* Headings */
    h1, h2, h3 { color: #e0e0f0 !important; }
    
    /* Streamlit overrides */
    .stMultiSelect > div { background: #1e1e3a; border-color: #2d2d5e; }
    .stSlider > div { color: #e0e0f0; }
    div[data-baseweb="select"] { background: #1e1e3a; }
    
    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #6c63ff, #a78bfa);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
        padding: 0.6rem;
    }
    .stButton > button:hover { opacity: 0.9; }
    
    /* Star rating row */
    .star-row { display: flex; gap: 6px; align-items: center; }
</style>
""", unsafe_allow_html=True)


# ─── Session state ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_engine():
    return RecommendationEngine()

engine = load_engine()

if 'recommendations' not in st.session_state:
    st.session_state.recommendations = pd.DataFrame()
if 'ratings' not in st.session_state:
    st.session_state.ratings = {}


# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎬 Movie Recommender")
    st.markdown("*AI-powered · Similarity-based*")
    st.divider()

    st.markdown("### 🎭 Your Preferences")

    all_genres = engine.get_all_genres()
    selected_genres = st.multiselect(
        "Favourite Genres",
        all_genres,
        default=["Action", "Drama"],
        help="Pick one or more genres you enjoy"
    )

    all_tags = engine.get_all_tags()
    selected_tags = st.multiselect(
        "Keywords / Themes",
        all_tags,
        default=["sci-fi", "action"],
        help="Add keywords that describe what you like"
    )

    st.divider()
    st.markdown("### 🔧 Filters")

    min_rating = st.slider("Minimum IMDb Rating", 0.0, 10.0, 7.5, 0.1)
    year_range = st.slider("Release Year Range", 1970, 2024, (1990, 2024))
    top_n      = st.slider("Number of Results", 3, 20, 8)

    st.divider()
    st.markdown("### ⚙️ Algorithm")
    method = st.radio(
        "Similarity Method",
        ["cosine", "jaccard", "hybrid"],
        format_func=lambda x: {
            "cosine":  "Cosine (TF-IDF)",
            "jaccard": "Jaccard Index",
            "hybrid":  "Hybrid (70/30)",
        }[x],
        help="cosine = best for text, jaccard = set overlap, hybrid = blended"
    )

    st.divider()
    recommend_btn = st.button("🚀 Get Recommendations", type="primary")


# ─── Main area ──────────────────────────────────────────────────────────────────
st.markdown("# 🎬 AI Movie Recommendation System")
st.markdown("Discover films tailored to your taste using content-based similarity matching.")

# Stats row
stats = engine.get_stats()
c1, c2, c3, c4 = st.columns(4)
for col, label, val in zip(
    [c1, c2, c3, c4],
    ["Movies in DB", "Genres Available", "Year Range", "Avg Rating"],
    [stats['total_movies'], stats['genres'], stats['year_range'], stats['avg_rating']],
):
    col.markdown(
        f'<div class="stat-box"><div class="stat-val">{val}</div>'
        f'<div class="stat-label">{label}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("")

# ─── Trigger recommendation ─────────────────────────────────────────────────────
if recommend_btn:
    if not selected_genres and not selected_tags:
        st.warning("⚠️ Please select at least one genre or keyword.")
    else:
        with st.spinner("Finding your perfect matches…"):
            recs = engine.recommend(
                selected_genres=selected_genres,
                selected_tags=selected_tags,
                min_rating=min_rating,
                min_year=year_range[0],
                max_year=year_range[1],
                method=method,
                top_n=top_n,
            )
            st.session_state.recommendations = recs

# ─── Results ────────────────────────────────────────────────────────────────────
if not st.session_state.recommendations.empty:
    recs = st.session_state.recommendations

    st.markdown(f"### ✨ Top {len(recs)} Recommendations for You")

    tab_cards, tab_table, tab_rate = st.tabs(["🃏 Cards View", "📊 Table View", "⭐ Rate Movies"])

    # ── Cards ──────────────────────────────────────────────────────────────────
    with tab_cards:
        for i, row in recs.iterrows():
            genres_html = "".join(
                f'<span class="badge badge-genre">{g.strip()}</span>'
                for g in row['genres'].split(',')
            )
            tags_html = "".join(
                f'<span class="badge">{t.strip()}</span>'
                for t in row['tags'].split(',')[:4]
            )
            bar_w = row['score_pct']
            stars_given = st.session_state.ratings.get(int(row['id']), 0)
            star_display = "⭐" * int(stars_given) if stars_given else "—"

            st.markdown(f"""
            <div class="rec-card">
              <div style="display:flex; align-items:flex-start; gap:16px;">
                <div class="rec-rank">#{i+1}</div>
                <div style="flex:1;">
                  <div class="rec-title">{row['title']} &nbsp;<span style="color:#9090b8;font-size:0.85rem;">({int(row['year'])})</span></div>
                  <div class="rec-meta">
                    ⭐ IMDb {row['rating']} &nbsp;|&nbsp;
                    🎯 Match {row['similarity_pct']}% &nbsp;|&nbsp;
                    📈 Score {row['score_pct']} &nbsp;|&nbsp;
                    Your rating: {star_display}
                  </div>
                  <div style="margin:6px 0 4px;">{genres_html}</div>
                  <div>{tags_html}</div>
                  <div class="score-bar-bg">
                    <div class="score-bar-fill" style="width:{bar_w}%;"></div>
                  </div>
                </div>
              </div>
            </div>
            """, unsafe_allow_html=True)

    # ── Table ──────────────────────────────────────────────────────────────────
    with tab_table:
        display_df = recs.copy()
        display_df.index = range(1, len(display_df) + 1)
        display_df.columns = ['ID', 'Title', 'Genres', 'Tags', 'Year', 'IMDb', 'Match %', 'Score']
        st.dataframe(display_df, use_container_width=True, height=400)

        csv = display_df.to_csv(index=False)
        st.download_button("⬇️ Download CSV", csv, "recommendations.csv", "text/csv")

    # ── Rate ───────────────────────────────────────────────────────────────────
    with tab_rate:
        st.markdown("Rate movies to improve future recommendations:")
        for _, row in recs.iterrows():
            col_title, col_stars = st.columns([3, 2])
            with col_title:
                st.markdown(f"**{row['title']}** ({int(row['year'])})")
            with col_stars:
                rating_val = st.select_slider(
                    f"rating_{int(row['id'])}",
                    options=[0, 1, 2, 3, 4, 5],
                    value=st.session_state.ratings.get(int(row['id']), 0),
                    format_func=lambda x: "—" if x == 0 else "⭐" * x,
                    label_visibility="collapsed",
                )
                if rating_val > 0:
                    st.session_state.ratings[int(row['id'])] = rating_val
                    engine.add_rating(int(row['id']), rating_val)

        if st.session_state.ratings:
            st.success(f"✅ {len(st.session_state.ratings)} movie(s) rated! Re-run recommendations to see the effect.")

elif not recommend_btn:
    # Welcome state
    st.markdown("""
    <div style="text-align:center; padding: 60px 20px; color: #6060a0;">
        <div style="font-size: 4rem;">🎬</div>
        <h3 style="color: #8080c0 !important;">Select your preferences in the sidebar</h3>
        <p>Choose genres, keywords, and filters — then hit <strong>Get Recommendations</strong>.</p>
    </div>
    """, unsafe_allow_html=True)


# ─── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    '<div style="text-align:center;color:#4040608;font-size:0.78rem;">'
    'AI Recommendation System · Content-Based Filtering · TF-IDF + Cosine Similarity'
    '</div>',
    unsafe_allow_html=True,
)
