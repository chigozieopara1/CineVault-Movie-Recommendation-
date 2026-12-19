# 🎬 Hybrid Movie Recommendation System
https://chigozieopara1-cinevault-movie-recommendation--app-vwwifb.streamlit.app/

### An End-to-End Machine Learning Recommendation Engine with an Interactive Streamlit Application

An end-to-end **hybrid movie recommendation system** developed using the MovieLens `ml-latest-small` dataset, containing **100,836 ratings from 610 users across 9,724 movies**.

This project addresses two fundamental challenges in recommender systems: **high matrix sparsity (98.30%) and cold-start scenarios**. It combines collaborative filtering and content-based filtering to deliver personalized movie recommendations and discover similar movies, even when user interaction history is unavailable.

### Key Features & Technical Implementation

**1. Data Engineering & Feature Enrichment**
- Processed and integrated MovieLens ratings, movie metadata, community tags, and external movie identifiers.
- Engineered content features by cleaning and combining movie genres and user-generated tags into a unified `text_soup` representation.
- Integrated the **TMDB REST API** to retrieve high-resolution movie poster URLs for popular titles with at least 20 ratings.
- Created a consolidated `enriched_movies.csv` dataset to support recommendation modeling and application-level visualization.

**2. Machine Learning & Model Evaluation**
- Implemented and evaluated collaborative filtering algorithms using **Scikit-Surprise**, including K-Nearest Neighbors (`KNNBasic`) and Singular Value Decomposition (`SVD`).
- Optimized the SVD model using 50 latent factors and evaluated performance using an 80/20 train-test split.
- Improved test RMSE from a naive baseline of **1.043 to approximately 0.870**, representing an approximately **16.6% reduction in prediction error**.
- Developed a complementary **TF-IDF vectorization and cosine similarity** engine using movie genres and community tags.
- Combined collaborative and content-based recommendation approaches to support personalized recommendations and item discovery without requiring an existing user profile.

**3. Interactive Streamlit Application**
- Developed an interactive web application with two recommendation modes:
  - **Personalized User Picks:** Generates recommendations based on a selected user's rating history.
  - **Similar to a Movie:** Identifies movies with similar content using TF-IDF and cosine similarity.
- Implemented cached model loading with `Joblib` to improve application responsiveness.
- Integrated TMDB movie posters into a responsive five-column visual recommendation grid.
- Added interactive sidebar controls and a dedicated Go trigger for a streamlined user experience.

### Technology Stack

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn, Scikit-Surprise
- **Recommendation Algorithms:** SVD, KNNBasic
- **Natural Language Processing:** TF-IDF, Cosine Similarity
- **API Integration:** TMDB REST API
- **Application Development:** Streamlit
- **Model Persistence:** Joblib
- **Version Control:** Git & GitHub

### Project Outcome

Successfully developed an end-to-end hybrid recommendation pipeline that integrates data engineering, machine learning, model evaluation, external API enrichment, and interactive application development.

The project demonstrates the practical application of **collaborative filtering, content-based recommendation, feature engineering, model validation, and deployment** in solving real-world recommendation challenges.
