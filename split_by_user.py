import numpy as np


def split_by_user(ratings, seed = 42, train_ratio = 0.8, val_ratio = 0.1):
    """Split ratings into training, validation and test sets by user."""

    if not (0 < train_ratio < 1 and 0 < val_ratio < 1 - train_ratio):
        raise ValueError("Invalid split ratios.")

    rng = np.random.default_rng(seed)

    train_rows = []
    val_rows = []
    test_rows = []

    for _, group in ratings.groupby("user_id"):
        idx = rng.permutation(group.index.to_numpy())
        n = len(idx)

        # Keep users with insufficient ratings in the training set
        if n < 3:
            train_rows.extend(idx)
            continue

        # Ensure at least one rating in each subset
        n_train = min(max(1, int(n * train_ratio)), n - 2)
        n_val = min(max(1, int(n * val_ratio)), n - n_train - 1)

        train_rows.extend(idx[:n_train])
        val_rows.extend(idx[n_train:n_train + n_val])
        test_rows.extend(idx[n_train + n_val:])

    train = ratings.loc[train_rows].copy()
    validation = ratings.loc[val_rows].copy()
    test = ratings.loc[test_rows].copy()

    return train, validation, test