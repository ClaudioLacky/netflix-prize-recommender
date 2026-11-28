import numpy as np


def reconstruct_k(U, s, Vt, user_means, k):
    """Reconstruct the rating matrix using the first k singular components."""

    # Retain the first k singular components
    Uk = U[:, :k]
    sk = s[:k]
    Vtk = Vt[:k, :]

    # Reconstruct the centered rating matrix
    Rhat_centered = (Uk * sk ) @ Vtk

    # Restore user means and enforce the rating scale
    Rhat = Rhat_centered + user_means[:, None]

    return np.clip(Rhat, 1.0, 5.0)
