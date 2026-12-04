from pathlib import Path
import polars as pl
import numpy as np
from models.forecasters import Forecaster
from validation.scoring import rps, brier, log_loss
from models.consts import PREDICTIONS, ID

def standardize_team_names(data: pl.DataFrame) -> pl.DataFrame:
    """Replaces each team's name with the name it appears under most often
    for its team id, so renamed teams keep one identity.

    Parameters
    ----------
    data : pl.DataFrame
        Match data with home_team/away_team and home_team_id/away_team_id.

    Returns
    -------
    pl.DataFrame
        The data with standardized team names. Rows without a team id keep
        their original name.
    """
    standardized = (pl.concat([data.select(pl.col("home_team_id").alias("team_id"), pl.col("home_team").alias("team_name")),
                               data.select(pl.col("away_team_id").alias("team_id"), pl.col("away_team").alias("team_name")),])
                               .filter(pl.col("team_id").is_not_null())
                               .group_by(["team_id", "team_name"]).len()
                               .sort(["team_id", "len", "team_name"], descending=[False, True, False])
                               .group_by("team_id", maintain_order=True).first()
                               .select("team_id", pl.col("team_name").alias("standardized_name")))
    
    return (data.join(standardized.rename({"team_id": "home_team_id", "standardized_name": "home_team_standardized"}),
                  on="home_team_id", how="left", maintain_order="left")
                  .join(standardized.rename({"team_id": "away_team_id", "standardized_name": "away_team_standardized"}),
                  on="away_team_id", how="left", maintain_order="left")
                  .with_columns(pl.coalesce(["home_team_standardized", "home_team"]).alias("home_team"),
                                pl.coalesce(["away_team_standardized", "away_team"]).alias("away_team"))
                                .drop(["home_team_standardized", "away_team_standardized"]))


def preprocess_data(data: pl.DataFrame) -> pl.DataFrame:
    """Preprocess data to add outcome columns pertaining to 1x2, over/under, and both teams to score. In addition, also standardize team
    names to ensure that renamed teams keep one identity.

    Parameters
    ----------
    data : pl.DataFrame
        Match data with home_team/away_team and home_team_id/away_team_id.

    Returns
    -------
    pl.DataFrame
        The data after preprocessing.
    """
    data = standardize_team_names(data)
    home_goals_col = "home_goals"
    away_goals_col = "away_goals"
    data = outcome_1x2(data, home_goals_col, away_goals_col)
    data = outcome_btts(data, home_goals_col, away_goals_col)
    data = outcome_ou_2p5(data, home_goals_col, away_goals_col)
    return data


def load_dataset(path: Path, leagues: tuple[str, ...] | None = None,
                 max_season: int | None = None) -> pl.DataFrame:
    """Loads the modelling dataset, restricted to leagues and seasons.

    Parameters
    ----------
    path : Path
        Path to the dataset
    leagues : tuple[str, ...]
        Leagues to include in the dataset
    max_season : int | None, optional
        Maximum season to include in the dataset, by default None

    Returns
    -------
    pl.DataFrame
        The loaded and filtered dataset.
    """
    data = pl.read_parquet(path)
    if leagues is not None:
        data = data.filter(pl.col("league").is_in(leagues))
    if max_season is not None:
        data = data.filter(pl.col("season") <= max_season)
    return preprocess_data(data)


def outcome_btts(data: pl.DataFrame, home_goals_col: str, away_goals_col: str) -> pl.DataFrame:
    """Adds a column to the DataFrame indicating whether both teams scored in a match.

    Parameters
    ----------
    data : pl.DataFrame
        Match data with home and away goals.
    home_goals_col : str
        Column name for home team goals.
    away_goals_col : str
        Column name for away team goals.

    Returns
    -------
    pl.DataFrame
        The DataFrame with the new column indicating whether both teams scored. 0 indicates that at least one team did not score, and 1 indicates that both teams scored.
    """
    col_name = f"outcome_{PREDICTIONS['btts']}"
    return data.with_columns(((pl.col(home_goals_col) > 0) & (pl.col(away_goals_col) > 0)).alias(col_name).cast(pl.Int8))


def outcome_ou_2p5(data: pl.DataFrame, home_goals_col: str, away_goals_col: str) -> pl.DataFrame:
    """Adds a column to the DataFrame indicating whether the total goals in a match were over 2.5.

    Parameters
    ----------
    data : pl.DataFrame
        Match data with home and away goals.
    home_goals_col : str
        Column name for home team goals.
    away_goals_col : str
        Column name for away team goals.

    Returns
    -------
    pl.DataFrame
        The DataFrame with the new column indicating whether the total goals were over 2.5. 0 indicates that the total goals were not over 2.5, and 1 indicates that the total goals were over 2.5.
    """
    col_name = f"outcome_{PREDICTIONS['ou25']}"
    return data.with_columns(((pl.col(home_goals_col) + pl.col(away_goals_col)) > 2.5).alias(col_name).cast(pl.Int8))


def outcome_1x2(data: pl.DataFrame, home_goals_col: str, away_goals_col: str) -> pl.DataFrame:
    """Adds a column to the DataFrame indicating the outcome of a match (1, X, 2).

    Parameters
    ----------
    data : pl.DataFrame
        Match data with home and away goals.
    home_goals_col : str
        Column name for home team goals.
    away_goals_col : str
        Column name for away team goals.

    Returns
    -------
    pl.DataFrame
        The DataFrame with the new column indicating the match outcome.
    """
    match_outcome = pl.when(pl.col(home_goals_col) > pl.col(away_goals_col)).then(0).\
    when(pl.col(home_goals_col) < pl.col(away_goals_col)).then(2).\
    when(pl.col(home_goals_col) == pl.col(away_goals_col)).then(1)
    col_name = f"outcome_{PREDICTIONS['1x2']}"
    return data.with_columns(match_outcome.alias(col_name))


def prepare_features_and_labels(data: pl.DataFrame, prediction: str, forecaster_name: str, id_col: str):
    """Prepares features and labels for evaluation.

    Parameters
    ----------
    data : pl.DataFrame
        The dataset containing match results and predictions.
    prediction : str
        The name of the column containing predicted probabilities.
    forecaster_name : str
        The name of the forecaster whose predictions are being evaluated.
    id_col : str
        The name of the column containing the ids of each row/data point.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        A tuple containing the features (predicted probabilities), labels (actual outcomes) and the unique identifiers of each data point.
    """
    prediction_col = f"{forecaster_name}_{prediction}"
    outcome_col = f"outcome_{prediction}"
    valid_data = data.filter(pl.col(prediction_col).is_not_null() & pl.col(outcome_col).is_not_null())
    X = valid_data[prediction_col].to_numpy()
    # X is originally 1d and will have the wrong shape of (n_valid_matches,) instead of (n_valid_matches, n_outcomes) 
    X = np.stack(X)
    y = valid_data[outcome_col].to_numpy().astype(int)
    ids = valid_data[id_col].to_numpy().astype(int)
    return X, y, ids


def compute_metric_score(X: np.ndarray, y: np.ndarray, metric: str):
    """Computes the score for a given metric.

    Parameters
    ----------
    X : np.ndarray
        Predicted probabilities for each outcome.
    y : np.ndarray
        Actual outcomes.
    metric : str
        The metric to compute.

    Returns
    -------
    float
        The computed metric score.
    """
    if metric.lower() in ("rps", "ranked probability score", "ranked_probability_score"):
        score = rps(X, y)
    elif metric.lower() in ("brier", "brier_score", "brier score"):
        score = brier(X, y)
    elif metric.lower() in ("log", "log loss", "log_loss"):
        score = log_loss(X, y)
    else:
        raise ValueError(f"Unsupported metric: '{metric}'. " "Supported metrics are: 'rps', 'brier', and 'log_loss'.")
    return score


def evaluate_forecaster_performance(data: pl.DataFrame, forecaster: Forecaster, predictions: list[str], 
                                    metrics: list[str], id_col : str | None = None) -> pl.DataFrame:
    """Evaluates the performance of a forecaster on the given dataset.

    Parameters
    ----------
    data : pl.DataFrame
        The dataset containing match results and predictions.
    forecaster : Forecaster
        The forecaster to evaluate.
    predictions : list[str]
        List of prediction columns to evaluate.
    metrics : list[str]
        List of metrics to compute for each prediction.
    id_col : str | None, optional
        The name of the column containing the ids of each row/data point. If None, defaults to the constant ID defined in models.consts.

    Returns
    -------
    pl.DataFrame
        A DataFrame containing the computed metrics for each match.
    """
    results_df_arr = []
    if id_col is None:
        id_col = ID
    for prediction in predictions:
        results = {}
        X, y, match_ids = prepare_features_and_labels(data, prediction, forecaster.name, id_col)
        results[f"{prediction}_{id_col}"] = match_ids
        for metric in metrics:
            score = compute_metric_score(X, y, metric)
            results[f"{prediction}_{metric}"] = score
        results_df_arr.append(pl.DataFrame(results))
    return pl.concat(results_df_arr, how="diagonal")