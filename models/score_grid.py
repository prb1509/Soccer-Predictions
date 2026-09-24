import numpy as np
from scipy.stats import poisson


def independent_poisson_grids(lambda_home: np.ndarray, lambda_away: np.ndarray,
                              max_goals: int = 15) -> np.ndarray:
    """Score grids for independent Poisson home and away goals.

    Parameters
    ----------
    lambda_home : np.ndarray
        Expected home goals, shape (n,).
    lambda_away : np.ndarray
        Expected away goals, shape (n,).
    max_goals : int, optional
        Index of the last row/column, which holds the Poisson tail mass
        ("max_goals or more"), so each grid sums to 1, by default 15.

    Returns
    -------
    np.ndarray
        Shape (n, max_goals + 1, max_goals + 1); entry [k, i, j] is
        P(home goals = i, away goals = j) for match k.
    """
    goals = np.arange(max_goals)
    lambda_home = np.asarray(lambda_home, dtype=float)[:, None]
    lambda_away = np.asarray(lambda_away, dtype=float)[:, None]
    home = np.concatenate([poisson.pmf(goals, lambda_home), poisson.sf(max_goals - 1, lambda_home)], axis=1)
    away = np.concatenate([poisson.pmf(goals, lambda_away), poisson.sf(max_goals - 1, lambda_away)], axis=1)
    return home[:, :, None] * away[:, None, :]