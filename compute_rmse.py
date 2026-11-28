import numpy as np


def compute_rmse(Rhat, ratings_df):
    """Compute RMSE between observed and predicted ratings."""

    #Extract user and item indices
    u = ratings_df["user_idx"].to_numpy()
    i = ratings_df["movie_idx"].to_numpy()

    # Retrieve observed and predicted ratings
    y_true = ratings_df["rating"].to_numpy(dtype=np.float64)
    y_pred = Rhat[u, i]

    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
