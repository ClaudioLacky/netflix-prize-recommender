import numpy as np


def rmse_on_test(Rhat, test_df):
    #Extract user and item indices
    u = test_df["user_idx"].to_numpy()
    i = test_df["movie_idx"].to_numpy()

    #Extract actual ratings
    y_true = test_df["rating"].to_numpy(dtype=np.float64)
    y_pred = Rhat[u, i]

    return float(np.sqrt(np.mean((y_true-y_pred)**2)))
