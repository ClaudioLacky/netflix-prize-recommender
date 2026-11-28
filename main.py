import gzip
import json

import numpy as np
import pandas as pd
import plt

from reconstruct_k import reconstruct_k
from compute_rmse import compute_rmse
from split_by_user import split_by_user

path = "data/film_ratings.dat"

#leggo il file e carico le colonne che mi servono
ratings = pd.read_csv(
path,
    sep="::",
    engine = "python",
    names=["user_id", "movie_id", "rating", "timestamp"],
    #names=["user_id", "movie_id", "rating"],
 )

#ratings = pd.read_csv(path)
#ratings = ratings[ratings["rating"] != -1].copy()



# rinomino le colonne nel formato che usi già
#ratings = ratings.rename(columns={
 #   "anime_id": "movie_id",
#})

ratings =  ratings[["user_id", "movie_id", "rating"]]


#user_counts = ratings["user_id"].value_counts()
#top_users = user_counts.head(7000).index
#ratings = ratings[ratings["user_id"].isin(top_users)].copy()

#item_counts = ratings["movie_id"].value_counts()
#top_items = item_counts.head(3000).index
#ratings = ratings[ratings["movie_id"].isin(top_items)].copy()

#ratings["rating"] = ratings["rating"] / 2

n_users = ratings["user_id"].nunique()
n_movies = ratings["movie_id"].nunique()
n_ratings = len(ratings)
densita = n_ratings/(n_users * n_movies)
sparsity = 1 - densita

print(f"Utenti: {n_users}")
print(f"Anime: {n_movies}")
print(f"Rating: {n_ratings}")
print(f"Densità: {densita * 100}")
print(f"Sparsità: {sparsity * 100}")
print('Controlli---------------')
print(ratings["rating"].value_counts().sort_index())
print(ratings["rating"].value_counts(normalize=True).sort_index())

#rimappo gli id in in quanto non sono consecutivi
user_map = {u: i for i,u in enumerate(ratings["user_id"].unique())}
movie_map = {m: i for i,m in enumerate(ratings["movie_id"].unique())}

ratings["user_idx"] = ratings["user_id"].map(user_map)
ratings["movie_idx"] = ratings["movie_id"].map(movie_map)

#divido il dataset in train e test
train, test = split_by_user(ratings, train_ratio=0.8)

#creo la matrice
R = np.full((n_users, n_movies), np.nan)
u = train["user_idx"].to_numpy()
m = train["movie_idx"].to_numpy()
r = train["rating"].to_numpy()

R[u,m] = r

plt.figure(figsize=(6,6))
plt.spy(~np.isnan(R), markersize=0.5)
plt.title("Sparsità della matrice utenti-film")
plt.xlabel("Film")
plt.ylabel("Utenti")
plt.show()

user_means = np.nanmean(R, axis=1)
global_mean = np.nanmean(R)
user_means = np.where(np.isnan(user_means), global_mean, user_means) #se un utente non ha votato nessun film

R_centering = R - user_means[:, None]
R_centered_filled = np.where(np.isnan(R_centering), 0, R_centering) #la svd non lavora con NaN

U, s, Vt = np.linalg.svd(R_centered_filled, full_matrices=False)

k_list = [5, 10, 20, 50, 100]
k_list = [k for k in k_list if k <= len(s)]

results = []

#trovo il k che riduce al minimo l'rmse
for k in k_list:
    Rhat = reconstruct_k(U, s, Vt, user_means, k)
    rmse = compute_rmse(Rhat, test)
    results.append([k, rmse])
result_df = pd.DataFrame(results, columns=["k", "rmse"])
plt.figure(figsize=(8,5))
plt.plot(result_df["k"], result_df["rmse"], marker="o")
plt.xlabel("Numero di fattori latenti (k)")
plt.ylabel("RMSE sul test set")
plt.title("Andamento dell'errore al variare di k")
plt.xticks(result_df["k"])
plt.grid(True, alpha=0.3)
plt.show()
print("\nRisultati:\n", result_df)

k_best = result_df.loc[result_df["rmse"].idxmin(), "k"]
Rhat_best = reconstruct_k(U, s, Vt, user_means, k_best)
rmse_best = min(result_df["rmse"])
print(f"Best k: {k_best}, con RMSE: {rmse_best}")

#Valuto il modello
errors = []
for _, row in test.iterrows():
    u = int(row["user_idx"])
    m = int(row["movie_idx"])
    r_true = row["rating"]
    r_pred = Rhat_best[u, m]
    errors.append((r_true - r_pred)**2)


rmse_global = np.sqrt(np.mean(errors))

errors = np.array(errors)
print(f"RMSE globale: {rmse_global}")
print("Errore medio:", errors.mean())
print("Errore massimo:", errors.max())
print("Errore minimo:", errors.min())

n_large = np.sum(errors >= 9)
total = len(errors)
print("Casi con errore ≥ 3 punti:", n_large)
print("Totale casi:", total)
perc_large = 100 * n_large / total
print(f"Percentuale errori gravi: {perc_large:.2f}%")


for i in range(10):
    row = test.sample(1).iloc[0]
    u = int(row["user_idx"])
    m = int(row["movie_idx"])
    print(f"Rating reale: {row['rating']:.3f} | Rating predetto: {Rhat_best[u, m]:.3f}")

abs_errors = np.sqrt(errors)
print("MAE:", abs_errors.mean())

print("90° percentile:", np.percentile(abs_errors, 90))
print("95° percentile:", np.percentile(abs_errors, 95))

plt.figure(figsize=(7,5))
plt.hist(abs_errors, bins=30)
plt.xlabel("Errore assoluto")
plt.ylabel("Frequenza")
plt.title("Distribuzione degli errori di predizione")
plt.grid(alpha=0.3)
plt.show()

y_true = test["rating"].to_numpy()
y_pred = Rhat_best[test["user_idx"], test["movie_idx"]]

plt.figure(figsize=(6,6))
plt.scatter(y_true, y_pred, alpha=0.3)
plt.xlabel("Rating reale")
plt.ylabel("Rating predetto")
plt.title("Rating reale vs predetto")
plt.plot([1,5],[1,5])
plt.xlim(1, 5)
plt.ylim(1, 5)
plt.show()




