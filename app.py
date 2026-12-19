import base64
from pathlib import Path
import joblib
import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from surprise import Dataset, Reader, SVD

st.set_page_config(page_title="CineVault Movie Recommender", layout="wide")

# --- BLACK BACKGROUND, WHITE SIDEBAR LABELS & GREEN BUTTON STYLING ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #000000;
        color: #FFFFFF;
    }
    [data-testid="stSidebar"] {
        background-color: #0E1117;
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p {
        color: #FFFFFF !important;
    }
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

BASE_DIR = Path(__file__).resolve().parent
TMDB_API_BASE = "".join(["https://api.", "themoviedb.org/3/movie/"])
TMDB_IMG_BASE = "".join(["https://image.", "tmdb.org/t/p/w500"])
OMDB_API_BASE = "".join(["https://www.", "https://omdbapi.com"])


def make_placeholder_poster(label="No Poster"):
    svg_ns = "".join(["http://www.", "w3.org/2000/svg"])
    svg = (
        f'<svg xmlns="{svg_ns}" width="300" height="450">'
        '<rect width="100%" height="100%" fill="#161B22"/>'
        '<rect x="12" y="12" width="276" height="426" rx="10" fill="none" '
        'stroke="#2D3748" stroke-width="2"/>'
        f'<text x="50%" y="50%" fill="#9BA6B2" font-family="sans-serif" '
        f'font-size="20" text-anchor="middle" dominant-baseline="middle">{label}</text>'
        "</svg>"
    )
    b64 = base64.b64encode(svg.encode("utf-8")).decode("utf-8")
    return f"data:image/svg+xml;base64,{b64}"


FALLBACK_POSTER = make_placeholder_poster("No Poster")


@st.cache_resource
def load_assets():
    movies_matches = list(BASE_DIR.rglob("*enriched*.csv"))
    ratings_matches = list(BASE_DIR.rglob("*ratings_clean*.csv")) or list(
        BASE_DIR.rglob("*ratings*.csv")
    )
    model_matches = list(BASE_DIR.rglob("*.joblib"))

    movies = pd.read_csv(movies_matches[0])
    ratings = pd.read_csv(ratings_matches[0])

    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(ratings[["userId", "movieId", "rating"]], reader)
    full_trainset = data.build_full_trainset()

    if model_matches:
        svd = joblib.load(model_matches[0])
        if getattr(svd, "trainset", None) is None:
            svd.trainset = full_trainset
    else:
        svd = SVD(n_factors=50, n_epochs=20, random_state=42)
        svd.fit(full_trainset)

    if "image_url" in movies.columns:
        movies["image_url"] = movies["image_url"].astype(str).str.strip()
        movies.loc[
            movies["image_url"].isin(["", "nan", "None", "NaN", "<NA>"]), "image_url"
        ] = pd.NA
    else:
        movies["image_url"] = pd.NA

    for id_col in ("tmdbId", "imdbId"):
        if id_col not in movies.columns:
            movies[id_col] = pd.NA

    movies["text_soup"] = movies["text_soup"].fillna("")
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf_matrix = tfidf.fit_transform(movies["text_soup"])
    return movies, ratings, svd, tfidf_matrix


def get_secret(key_name):
    try:
        return str(st.secrets.get(key_name, "")).strip()
    except Exception:
        return ""


@st.cache_data(show_spinner=False)
def lookup_missing_poster(tmdb_id, imdb_id):
    tmdb_key = get_secret("TMDB_API_KEY")
    if tmdb_key and pd.notna(tmdb_id):
        try:
            resp = requests.get(
                f"{TMDB_API_BASE}{int(float(tmdb_id))}",
                params={"api_key": tmdb_key},
                timeout=4,
            )
            if resp.status_code == 200:
                poster_path = resp.json().get("poster_path")
                if poster_path:
                    return f"{TMDB_IMG_BASE}{poster_path}"
        except (requests.RequestException, ValueError):
            pass

    omdb_key = get_secret("OMDB_API_KEY")
    if omdb_key and pd.notna(imdb_id):
        try:
            imdb_code = f"tt{str(int(float(imdb_id))).zfill(7)}"
            resp = requests.get(
                OMDB_API_BASE,
                params={"i": imdb_code, "apikey": omdb_key},
                timeout=4,
            )
            if resp.status_code == 200:
                poster = resp.json().get("Poster")
                if poster and poster != "N/A":
                    return poster
        except (requests.RequestException, ValueError):
            pass

    return None


def resolve_poster(row):
    if pd.notna(row.image_url):
        return row.image_url
    fetched = lookup_missing_poster(row.tmdbId, row.imdbId)
    return fetched if fetched else FALLBACK_POSTER


def display_grid(df_recs):
    cols = st.columns(5)
    for col, row in zip(cols, df_recs.itertuples()):
        with col:
            st.image(resolve_poster(row), width=180)
            st.markdown(f"**{row.title}**")
            avg_text = f"{row.avg_rating:.2f}" if pd.notna(row.avg_rating) else "N/A"
            st.caption(f"{row.genres} | Avg: {avg_text}")


movies, ratings, svd, tfidf_matrix = load_assets()

st.title("CineVault Movie Recommendation System")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Find Recommendations")

mode = st.sidebar.selectbox(
    "1. Choose Recommendation Mode",
    ["For a User (SVD)", "Similar to a Movie (Tags & Genres)"],
)

if mode == "For a User (SVD)":
    user_id = st.sidebar.selectbox(
        "2. Select User ID",
        sorted(ratings["userId"].unique()),
    )
else:
    movie_choices = movies[movies["n_ratings"] >= 20]["title"].sort_values()
    selected_title = st.sidebar.selectbox(
        "2. Pick a Movie You Liked",
        movie_choices,
    )

go_clicked = st.sidebar.button("Go", type="primary", use_container_width=True)

# --- MAIN RESULTS AREA ---
if go_clicked:
    if mode == "For a User (SVD)":
        watched = set(ratings[ratings["userId"] == user_id]["movieId"])
        candidates = movies[
            (~movies["movieId"].isin(watched)) & (movies["n_ratings"] >= 20)
        ].copy()

        candidates["pred_score"] = [
            svd.predict(int(user_id), int(mid)).est for mid in candidates["movieId"]
        ]
        top_recs = candidates.sort_values("pred_score", ascending=False).head(5)

        st.subheader(f"Top 5 Personalized Picks for User {user_id}")
        display_grid(top_recs)

    else:
        idx = movies[movies["title"] == selected_title].index[0]
        sim_scores = list(
            enumerate(linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten())
        )
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

        rec_indices = [
            i
            for i, _ in sim_scores
            if i != idx and movies.loc[i, "n_ratings"] >= 20
        ][:5]

        top_recs = movies.iloc[rec_indices]
        st.subheader(f"Movies Similar to {selected_title}")
        display_grid(top_recs)
else:
    st.info(
        "Choose your options in the sidebar and click **Go** to generate movie recommendations."
    )
    st.subheader("Featured Movies in CineVault")
    featured_pool = movies[(movies["n_ratings"] >= 50) & (movies["image_url"].notna())]
    if len(featured_pool) >= 5:
        display_grid(featured_pool.sample(n=5))
