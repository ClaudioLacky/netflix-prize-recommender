import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from reconstruct_k import reconstruct_k
from compute_rmse import compute_rmse
from split_by_user import split_by_user


# Dataset loading and preprocessing
path = "data/film_ratings.dat"

ratings = pd.read_csv(
path,
    sep="::",
    engine = "python",
    names=["user_id", "movie_id", "rating", "timestamp"],
 )

ratings =  ratings[["user_id", "movie_id", "rating"]]

n_users = ratings["user_id"].nunique()
n_movies = ratings["movie_id"].nunique()
n_ratings = len(ratings)

density = n_ratings/(n_users * n_movies)
sparsity = 1 - density

print(f"Users: {n_users}")
print(f"Movies: {n_movies}")
print(f"Ratings: {n_ratings}")
print(f"Density: {density:.2%}")
print(f"Sparsity: {sparsity:.2%}")


# Map original IDs to consecutive matrix indices
user_map = {u: i for i, u in enumerate(ratings["user_id"].unique())}
movie_map = {m: i for i, m in enumerate(ratings["movie_id"].unique())}

ratings["user_idx"] = ratings["user_id"].map(user_map)
ratings["movie_idx"] = ratings["movie_id"].map(movie_map)


# Split ratings into training, validation and test sets
train, validation, test = split_by_user(
    ratings,
    seed=42,
    train_ratio=0.8,
    val_ratio=0.1,
)

print("\nDataset split:")
print(f"Training: {len(train)} ({len(train) / n_ratings:.2%})")
print(f"Validation: {len(validation)} ({len(validation) / n_ratings:.2%})")
print(f"Test: {len(test)} ({len(test) / n_ratings:.2%})")


# Build the user-item matrix using training ratings only
R = np.full((n_users, n_movies), np.nan)

u = train["user_idx"].to_numpy()
m = train["movie_idx"].to_numpy()
r = train["rating"].to_numpy()

R[u, m] = r

plt.figure(figsize=(6, 6))
plt.spy(~np.isnan(R), markersize=0.5)
plt.title("Training User-Item Matrix Sparsity")
plt.xlabel("Movies")
plt.ylabel("Users")
plt.tight_layout()
plt.show()


# Center ratings using training user means
user_means = np.nanmean(R, axis=1)
global_mean = np.nanmean(R)

user_means = np.where(
    np.isnan(user_means), global_mean, user_means
)

R_centered = R - user_means[:, None]
R_centered_filled = np.where(np.isnan(R_centered), 0, R_centered)


# Singular Value Decomposition
U, s, Vt = np.linalg.svd(
    R_centered_filled,
    full_matrices=False,
)


# Select the number of latent factors on the validation set
k_list = [5, 10, 20, 50, 100]
k_list = [k for k in k_list if k <= len(s)]

results = []

for k in k_list:
    Rhat = reconstruct_k(U, s, Vt, user_means, k)
    validation_rmse = compute_rmse(Rhat, validation)

    results.append([k, validation_rmse])

result_df = pd.DataFrame(
    results,
    columns=["k", "validation_rmse"],
)

print("\nValidation results:")
print(result_df.to_string(index=False))

k_best = int(
    result_df.loc[result_df["validation_rmse"].idxmin(), "k"]
)

best_validation_rmse = result_df["validation_rmse"].min()

print(f"\nBest k: {k_best}")
print(f"Validation RMSE: {best_validation_rmse:.4f}")

plt.figure(figsize=(8, 5))
plt.plot(
    result_df["k"],
    result_df["validation_rmse"],
    marker="o",
)
plt.xlabel("Number of Latent Factors (k)")
plt.ylabel("Validation RMSE")
plt.title("Latent Factor Selection")
plt.xticks(k_list)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# Evaluate the selected model on the independent test set
Rhat_best = reconstruct_k(U, s, Vt, user_means, k_best)

test_rmse = compute_rmse(Rhat_best, test)

y_true = test["rating"].to_numpy(dtype=np.float64)
y_pred = Rhat_best[
    test["user_idx"].to_numpy(),
    test["movie_idx"].to_numpy(),
]

errors = y_true - y_pred
abs_errors = np.abs(errors)
squared_errors = errors ** 2

mae = np.mean(abs_errors)
n_large = np.sum(abs_errors >= 3)
total = len(errors)
perc_large = 100 * n_large / total

print("\nTest results:")
print(f"RMSE: {test_rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"Mean squared error: {squared_errors.mean():.4f}")
print(f"Maximum absolute error: {abs_errors.max():.4f}")
print(f"Minimum absolute error: {abs_errors.min():.4f}")
print(f"90th percentile: {np.percentile(abs_errors, 90):.4f}")
print(f"95th percentile: {np.percentile(abs_errors, 95):.4f}")
print(f"Large errors (>= 3): {n_large}")
print(f"Total predictions: {total}")
print(f"Large error percentage: {perc_large:.2f}%")


# Display representative test predictions
print("\nSample predictions:")

samples = test.sample(n=min(10, len(test)), random_state=42)

for _, row in samples.iterrows():
    u = int(row["user_idx"])
    m = int(row["movie_idx"])

    print(
        f"Actual: {row['rating']:.2f} | "
        f"Predicted: {Rhat_best[u, m]:.2f}"
    )


# Visualize the test error distribution
plt.figure(figsize=(7, 5))
plt.hist(abs_errors, bins=30)
plt.xlabel("Absolute Error")
plt.ylabel("Frequency")
plt.title("Test Prediction Error Distribution")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# Compare observed and predicted ratings
plt.figure(figsize=(6, 6))
plt.scatter(y_true, y_pred, alpha=0.3)
plt.plot([1, 5], [1, 5], linestyle="--")
plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")
plt.title("Actual vs. Predicted Ratings")
plt.xlim(1, 5)
plt.ylim(1, 5)
plt.tight_layout()
plt.show()





