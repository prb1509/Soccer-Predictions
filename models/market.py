import numpy as np


def proportional_probabilities(odds: np.ndarray) -> np.ndarray:
    """Removes the bookmaker margin by rescaling implied probabilities
    to sum to 1.

    Parameters
    ----------
    odds : np.ndarray
        Decimal odds, shape (n, k) for n markets of k outcomes.

    Returns
    -------
    np.ndarray
        Probabilities, shape (n, k). Rows with missing odds are NaN.
    """
    implied = 1 / np.asarray(odds, dtype=float)
    return implied / implied.sum(axis=1, keepdims=True)


def shin_probabilities(odds: np.ndarray, n_iter: int = 100) -> np.ndarray:
    """Removes the bookmaker margin with Shin's method.
    Given implied probabilities pi_i = 1/odds_i and B = sum(pi_i), 
    the fair probabilities are as follows:
    
    p_i(z) = (sqrt(z^2 + 4 (1 - z) pi_i^2 / B) - z) / (2 (1 - z))

    where z in [0, 1), the insider share, makes the p_i sum to 1. The sum
    is sqrt(B) >= 1 at z = 0 and falls below 1 as z -> 1, so z is found by
    bisection, which works for any number of outcomes (including two-way
    markets such as over/under).

    Parameters
    ----------
    odds : np.ndarray
        Decimal odds, shape (n, k) with k >= 2.
    n_iter : int, optional
        Bisection steps, by default 100 (well past float precision).

    Returns
    -------
    np.ndarray
        Probabilities, shape (n, k). Rows with missing odds, or with a
        booksum below 1 (a negative margin, almost always a data error;
        Shin's equation has no solution in [0, 1)), are NaN.
    """
    implied = 1 / np.asarray(odds, dtype=float)
    implied[~(implied.sum(axis=1) >= 1)] = np.nan
    booksum = implied.sum(axis=1, keepdims=True)

    def fair(z: np.ndarray) -> np.ndarray:
        return (np.sqrt(z ** 2 + 4 * (1 - z) * implied ** 2 / booksum) - z) / (2 * (1 - z))

    low = np.zeros_like(booksum)
    high = np.full_like(booksum, 1 - 1e-12)
    for _ in range(n_iter):
        mid = (low + high) / 2
        too_high = fair(mid).sum(axis=1, keepdims=True) > 1
        low = np.where(too_high, mid, low)
        high = np.where(too_high, high, mid)
    return fair((low + high) / 2)
