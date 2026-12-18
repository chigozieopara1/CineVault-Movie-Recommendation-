import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

st.set_page_config(page_title="CineVault Movie Recommender", layout="wide")
st.markdown(
    """
    <style>
    /* Main page background to pure black & text to white */
    .stApp {
        background-color: #000000;
        color: #FFFFFF;
    }

    /* Sidebar background to dark charcoal/black */
    [data-testid="stSidebar"] {
        background-color: #0E1117;
    }

    /* Sidebar 'Go' button to green */
    [data-testid="stSidebar"] .stButton > button {
        background-color: #1DB954 !important;
        color: #FFFFFF !important;
        border: none !important;
        font-weight: 600;
    }

    [data-testid="stSidebar"] .stButton > button:hover {
        background-color: #179443 !important;
        color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


FALLBACK_POSTER = "https://placeholder.com"

@st.cache_resource
def load_assets():
    movies = pd.read_csv("data/processed/enriched_movies.csv")
    ratings = pd.read_csv("data/raw/ratings.csv")
    svd = joblib.load("models/svd_model.joblib")

    # Clean image_url column so empty strings or spaces become proper NaN
    if "image_url" in movies.columns:
        movies["image_url"] = movies["image_url"].astype(str).str.strip()
        movies.loc[movies["image_url"].isin(["", "nan", "None", "NaN"]), "image_url"] = pd.NA
    else:
        movies["image_url"] = pd.NA

    movies["text_soup"] = movies["text_soup"].fillna("")
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf_matrix = tfidf.fit_transform(movies["text_soup"])
    return movies, ratings, svd, tfidf_matrix

movies, ratings, svd, tfidf_matrix = load_assets()

st.title("Movie Recommendation System")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Find Recommendations")

# Dropdown 1: Recommendation Mode
mode = st.sidebar.selectbox(
    "1. Choose Recommendation Mode",
    ["For a User (SVD)", "Similar to a Movie (Tags & Genres)"]
)

# Dropdown 2: User ID or Movie Title
if mode == "For a User (SVD)":
    user_id = st.sidebar.selectbox(
        "2. Select User ID",
        sorted(ratings["userId"].unique())
    )
else:
    movie_choices = movies[movies["n_ratings"] >= 20]["title"].sort_values()
    selected_title = st.sidebar.selectbox(
        "2. Pick a Movie You Liked",
        movie_choices
    )

# Go Button right below the 2 dropdowns
go_clicked = st.sidebar.button("Go", type="primary", use_container_width=True)

# --- DISPLAY HELPER ---
def display_grid(df_recs):
    cols = st.columns(5)
    for col, row in zip(cols, df_recs.itertuples()):
        with col:
            poster_url = row.image_url if pd.notna(row.image_url) else FALLBACK_POSTER
            st.image(poster_url, width=180)
            st.markdown(f"**{row.title}**")
            st.caption(f"{row.genres} | Avg: {row.avg_rating:.2f}")

# --- MAIN RESULTS AREA ---
if go_clicked:
    if mode == "For a User (SVD)":
        watched = set(ratings[ratings["userId"] == user_id]["movieId"])
        # Filter to unwatched popular movies that have valid posters
        candidates = movies[
            (~movies["movieId"].isin(watched))
            & (movies["n_ratings"] >= 20)
            & (movies["image_url"].notna())
        ].copy()

        # Fallback if fewer than 5 movies have posters
        if len(candidates) < 5:
            candidates = movies[(~movies["movieId"].isin(watched)) & (movies["n_ratings"] >= 20)].copy()

        candidates["pred_score"] = [svd.predict(user_id, mid).est for mid in candidates["movieId"]]
        top_recs = candidates.sort_values("pred_score", ascending=False).head(5)

        st.subheader(f"Top 5 Personalized Picks for User {user_id}")
        display_grid(top_recs)

    else:
        idx = movies[movies["title"] == selected_title].index[0]
        sim_scores = list(enumerate(linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        # Prefer similar movies that have valid posters
        rec_indices = [
            i for i, _ in sim_scores
            if i != idx and movies.loc[i, "n_ratings"] >= 20 and pd.notna(movies.loc[i, "image_url"])
        ][:5]

        if len(rec_indices) < 5:
            rec_indices = [i for i, _ in sim_scores if i != idx and movies.loc[i, "n_ratings"] >= 20][:5]

        top_recs = movies.iloc[rec_indices]
        st.subheader(f"Movies Similar to {selected_title}")
        display_grid(top_recs)
else:
    st.info("Choose your options in the sidebar and click **Go** to generate movie recommendations.")