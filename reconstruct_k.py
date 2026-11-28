import numpy as np


def reconstruct_k(U, s, Vt, user_means, k):
    Uk = U[:, :k]
    sk = s[:k]
    Vtk = Vt[:k, :]

    Rhat_centered = (Uk * sk ) @ Vtk
    Rhat = Rhat_centered + user_means[:, None]
    Rhat = np.clip(Rhat, 1.0, 5.0)

    return Rhat