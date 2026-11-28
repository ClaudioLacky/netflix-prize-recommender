import numpy as np


def split_by_user(ratings, seed = 42, train_ratio = 0.8):

    rng = np.random.default_rng(seed)
    train_rows = []
    test_rows = []

    for user_id, group in ratings.groupby("user_id"):
        idx = group.index.to_numpy()
        n = len(idx)

        if n == 1:
            train_rows.extend(idx)
            continue

        n_train = int(n * train_ratio)
        perm = rng.permutation(n)

        train_idx = idx[perm[:n_train]]
        test_idx = idx[perm[n_train:]]

        train_rows.extend(train_idx)
        test_rows.extend(test_idx)

    train = ratings.loc[train_rows].copy()
    test = ratings.loc[test_rows].copy()

    return train, test