import numpy as np
import numpy.typing as npt
from scipy.stats import poisson
import polars as pl
from models.consts import GRID_MAX_GOALS, PREDICTIONS
from itertools import product

def independent_poisson_grids(lambda_home: np.ndarray, lambda_away: np.ndarray,
                              max_goals: int = GRID_MAX_GOALS) -> np.ndarray:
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


def prob_ou(grid: pl.Series, threshold: float = 2.5) -> list[float, float]:
    """Get the probability of under/over threshold goals from a score grid.

    Parameters
    ----------
    grid : pl.Series
        Score grid for a match.
    threshold : float, optional
        Threshold goals for under/over probabilities, by default 2.5

    Returns
    -------
    list[float, float]
        Array of probability of under threshold, probability of over threshold in that order
    """
    grid = grid.to_numpy()
    n = int(grid.size**0.5)
    matrix = grid.reshape(n, n)
    p = 0
    for row, col in product(range(n), range(n)):
        if row + col < threshold:
            p += matrix[row, col]
    return [p, 1 - p] 
    

def prob_btts(grid: pl.Series) -> list[float, float]:
    """Get the probability of both teams scoring from a score grid.

    Parameters
    ----------
    grid : pl.Series
        Score grid for a match.


    Returns
    -------
    list[float, float]
        Array of probability of both teams not scoring, probability of both teams scoring in that order.
    """
    grid = grid.to_numpy()
    n = int(grid.size**0.5)
    matrix = grid.reshape(n, n)
    p_home_does_not_score = matrix[0,:].sum()
    p_away_does_not_score = matrix[:,0].sum()
    p_not_btts = p_home_does_not_score + p_away_does_not_score -  matrix[0, 0]
    return [p_not_btts, 1 - p_not_btts]


def prob_1x2(grid: pl.Series) -> list[float, float, float]:
    """Get the probability of each 1x2 outcome from a score grid.

    Parameters
    ----------
    grid : pl.Series
        Score grid for a match.

    Returns
    -------
    list[float, float, float]
        Array of probability of home win, draw, and away win in that order.
    """
    grid = grid.to_numpy()
    n = int(grid.size**0.5)
    matrix = grid.reshape(n, n)
    return [np.tril(matrix, k=-1).sum(), np.diag(matrix).sum(), np.triu(matrix, k=1).sum()]


def map_probs_from_grids(grids: pl.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map probabilities from score grids.

    Parameters
    ----------
    grids : pl.Series
        Score grids for multiple matches.


    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Array of probabilities for each category (1x2, OU, BTTS).
    """
    p_1x2 = [prob_1x2(grid) for grid in grids]
    p_ou = [prob_ou(grid) for grid in grids]
    p_btts = [prob_btts(grid) for grid in grids]
    return np.array(p_1x2), np.array(p_ou), np.array(p_btts)


def model_probs_from_grids(grid_col: str, data: pl.DataFrame) -> pl.DataFrame:
    """Map predicted probabilities from score grids.

    Parameters
    ----------
    grid_col : str
        Name of the column containing score grids.
    data : pl.DataFrame
        DataFrame with score grids.

    Returns
    -------
    pl.DataFrame
        DataFrame with added columns for each category.
    """
    grids = data[grid_col]
    p_1x2, p_ou, p_btts = map_probs_from_grids(grids)
    col_name_1x2 = PREDICTIONS["1x2"]
    col_name_ou25 = PREDICTIONS["ou25"]
    col_name_btts = PREDICTIONS["btts"]
    return data.with_columns([pl.Series(p_1x2).alias(col_name_1x2),
                              pl.Series(p_ou).alias(col_name_ou25),
                              pl.Series(p_btts).alias(col_name_btts)])


def log_loss(probs: npt.NDArray[np.float64], outcome_idx: npt.NDArray[np.int_]) -> npt.NDArray[np.float64]:
    """Calculate the log loss for predicted probabilities.

    Parameters
    ----------
    probs : npt.NDArray[np.float64]
        Array of predicted probabilities for each outcome.
    outcome_idx : npt.NDArray[np.int_]
        Index of the actual outcome.

    Returns
    -------
    npt.NDArray[np.float64]
        Log loss for each prediction.
    """
    # each outcome_idx corresponds to an element of a row in probs; ie, column index
    # so basically get an array of row indices from the size to get the correct element from each row
    row_indices = np.arange(len(outcome_idx))
    return -np.log(probs[row_indices, outcome_idx])


def brier(probs: npt.NDArray[np.float64], outcome_idx: npt.NDArray[np.int_]) -> npt.NDArray[np.float64]:
    """Multi-class Brier score.

    Parameters
    ----------
    probs : npt.NDArray[np.float64]
        Array of predicted probabilities for each outcome.
    outcome_idx : npt.NDArray[np.int_]
        Index of the actual outcome.

    Returns
    -------
    npt.NDArray[np.float64]
        The Brier score for each prediction.
    """
    # create an array of zeros with the same shape as probs
    actual = np.zeros_like(probs)
    # set the actual outcomes to 1
    actual[np.arange(len(outcome_idx)), outcome_idx] = 1
    return np.sum((probs - actual) ** 2, axis=1)


def rps(probs: npt.NDArray[np.float64], outcome_idx: npt.NDArray[np.int_]) -> npt.NDArray[np.float64]:
    """Ranked Probability Score, ordinal order: [home, draw, away].
    0 = perfect, 1 = worst.

    Parameters
    ----------
    probs : npt.NDArray[np.float64]
        Array of predicted probabilities for each outcome.
    outcome_idx : npt.NDArray[np.int_]
        Index of the actual outcome.

    Returns
    -------
    npt.NDArray[np.float64]
        The ranked probability score for each prediction.
    """
    # create an array of zeros with the same shape as probs
    actual = np.zeros_like(probs)
    # set the actual outcomes to 1
    actual[np.arange(len(outcome_idx)), outcome_idx] = 1
    # compute cumulative sums along the last axis (outcome axis)
    cum_probs = np.cumsum(probs, axis=1)
    cum_actual = np.cumsum(actual, axis=1)
    return np.sum((cum_probs - cum_actual) ** 2, axis=1) / (probs.shape[1] - 1)