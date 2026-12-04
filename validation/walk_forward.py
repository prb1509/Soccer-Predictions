import logging
from datetime import date
import polars as pl
from joblib import Parallel, delayed
from models.forecasters import Forecaster, RefitForecaster, MarketOddsForecaster
from collections.abc import Iterator
from validation.scoring import model_probs_from_grids
from models.consts import ID, FIRST_XG_SEASON
from exceptions import InvalidMatchDataError, InvalidParameterError, LeakageError
logger = logging.getLogger(__name__)

def name_forecaster_cols(data: pl.DataFrame, forecaster_name: str) -> pl.DataFrame:
    """
    Rename columns in the DataFrame to include the forecaster's name as a prefix, except for the 'match_id' column.

    Parameters
    ----------
    data : pl.DataFrame
        Dataframe the forecaster forecasts on, containing match data and predictions.
    forecaster_name : str
        Name of the forecaster to prefix to the column names.

    Returns
    -------
    pl.DataFrame
        Dataframe with renamed columns.
    """
    for col in data.columns:
        if col != ID:
            col_name = f"{forecaster_name}_{col}"
            data = data.rename({col: col_name})
    return data


def check_forecaster_column_name_duplication(data: pl.DataFrame, forecaster_name : str):
    """Checks for forecaster name duplication so that columns are not overwritten by accident.
    NOTE TO SELF: This check has a false positive if a forecaster name is a prefix of another forecaster name. 

    Parameters
    ----------
    data : pl.DataFrame
        Data containing columns.
    forecaster_name : str
        Name of forecaster.
    """
    for column in data.columns:
        if column.startswith(f"{forecaster_name}_"):
            raise ValueError(f"Column {column} already exists in the DataFrame.")

    
def has_result() -> pl.Expr:
    """Check whether a match has been played; ie, has a result.

    Returns
    -------
    pl.Expr
        Polars expression that evaluates to True for matches that have been played.
    """
    return pl.col("is_result")


def results_before_date(data: pl.DataFrame) -> pl.DataFrame:
    """Count for each date, the number of results dated strictly before it.

    Parameters
    ----------
    data : pl.DataFrame
        DataFrame containing match data with a 'match_date' column.

    Returns
    -------
    pl.DataFrame
        DataFrame with 'match_date' and 'results_before' columns.
    """
    return (data.group_by("match_date")
            .agg(has_result().sum().alias("n_results"))
            .sort("match_date")
            .with_columns((pl.col("n_results").cum_sum() - pl.col("n_results")).alias("results_before"))
            .select("match_date", "results_before"))


def get_min_history(data: pl.DataFrame, through_season: int | None, min_results: int = 306) -> int:
    """
    Return the minimum number of historical results required for a fit for a given league.

    Parameters
    ----------
    data : pl.DataFrame
        The dataset for which to calculate minimum history.
    through_season : int | None
        The season up to which to consider historical results.
    min_results : int, optional
        The minimum number of results required, by default 306

    Returns
    -------
    int
        The minimum number of historical results required for a fit.
    """
    if data.height == 0:
        logger.info("Given data frame is empty. Returning 0.")
        return 0
    max_season = data["season"].max()
    if through_season is not None:
        min_season = through_season
    else:
        min_season = data["season"].min()
    history_size = data.filter(pl.col("season") <= min_season).filter(has_result()).height
    while history_size < min_results:
        logger.warning("%s has only %d results through season %s, less than the minimum of %d.  ",
                       data["league"].unique().to_list()[0], history_size, min_season, min_results)
        if min_season >= max_season:
            logger.warning("No more seasons to add, returning %d as the minimum history.", history_size)
            break
        min_season += 1
        history_size = data.filter(pl.col("season") <= min_season).filter(has_result()).height
    return history_size


def split_by_partition(rows: pl.DataFrame,
                     partition_by: str | None) -> Iterator[tuple[str | None, pl.DataFrame]]:
    """Splits dataset by a given partition column, yielding each partition in a given order.

    Parameters
    ----------
    rows : pl.DataFrame
        The dataset to split into partitions.
    partition_by : str | None
        The column name to partition by. If None, yields the entire dataset as a single partition.

    Yields
    ------
    tuple[str | None, pl.DataFrame]
        A tuple containing the partition name (as a string) and the corresponding rows for that partition.
        If partition_by is None, yields (None, rows).
    """
    if partition_by is None:
        yield None, rows
    else:
        for value in rows[partition_by].cast(pl.String).unique().sort().to_list():
            yield value, rows.filter(pl.col(partition_by).cast(pl.String) == value)


def plan_refits(data: pl.DataFrame, min_history: int, refit_after: int) -> list[dict]:
    """Plan the dates to refit the model on during walk forward backtesting.

    Parameters
    ----------
    data : pl.DataFrame
        The dataset for which to plan refits.
    min_history : int
        The minimum number of historical results required for a fit.
    refit_after : int
        The number of results after which to refit the model.

    Returns
    -------
    list[dict]
        A list of dictionaries containing the cutoff dates and prediction dates for each refit.
    """
    at_last_fit = 0
    tasks = []
    for match_date, matches_before_date in results_before_date(data).iter_rows():
        if matches_before_date < min_history:
            continue
        if not tasks or matches_before_date - at_last_fit >= refit_after:
            if tasks:
                tasks[-1]["predict_dates"] = tuple(dates)
            cutoff, dates, at_last_fit = match_date, [], matches_before_date
            tasks.append({"cutoff": cutoff, "predict_dates": dates})
        dates.append(match_date)
    return tasks


def get_usable_rows(data: pl.DataFrame, forecaster: Forecaster) -> pl.DataFrame:
    """Return the rows that can be predicted by a forecaster.

    Parameters
    ----------
    data : pl.DataFrame
        The dataset containing match data.
    forecaster : Forecaster
        The forecaster for which to determine usable rows.

    Returns
    -------
    pl.DataFrame
        A DataFrame containing only the rows that can be predicted by the given forecaster.
    """
    usable = data.filter(has_result(), *(pl.col(p).is_not_null() for p in forecaster.predictors))
    return usable


def walk_forward_refit(forecaster: RefitForecaster, data: pl.DataFrame, n_jobs: int) -> pl.DataFrame:
    """Perform a walk forward backtest with a forecaster that is continuously refit after some interval.

    Parameters
    ----------
    forecaster : RefitForecaster
        The forecaster that predicts on the data.
    data : pl.DataFrame
        Data to fit and predict on.
    n_jobs : int
        Number of jobs to run in parallel for refitting.

    Returns
    -------
    pl.DataFrame
        Input dataset with forecaster predictions added to it.
    """
    check_forecaster_column_name_duplication(data, forecaster.name)
    usable = get_usable_rows(data, forecaster)
    jobs = []
    min_history = get_min_history(usable, FIRST_XG_SEASON)
    if usable.height == 0:
        logger.info("No usable data found. Exiting walk forward early and returning the data as is.")
        return data
    partition = usable["league"].unique().to_list()[0]

    # loop through cutoff dates and dates to predict 
    for task in plan_refits(usable, min_history, forecaster.refit_after):
        dates = task["predict_dates"]
        cutoff = task["cutoff"]
        fixtures = usable.filter(pl.col("match_date").is_in(dates))
        if fixtures.height == 0:
            continue
        history = usable.filter((pl.col("match_date") < cutoff) & has_result())
        jobs.append(delayed(fit_and_predict)(forecaster, history, fixtures, cutoff, partition))
    logger.info("%s partition %s: %d fits", forecaster.name, partition, len(jobs))

    results = [r for r in Parallel(n_jobs=n_jobs)(jobs) if r is not None and r.height != 0]
    if results == [] or results is None:
        logger.info("Results produced are empty so returning the data as is.")
        return data
    combined_results = pl.concat(results)
    combined_results_with_probs = name_forecaster_cols(model_probs_from_grids("grid", combined_results), forecaster.name)
    return data.join(combined_results_with_probs, on=ID, how="left")


def walk_forward_market(forecaster: MarketOddsForecaster, data: pl.DataFrame) -> pl.DataFrame:
    """Perform a walk forward backtest with a market forecaster that is requires no refitting. 

    Parameters
    ----------
    forecaster : MarketOddsForecaster
        Forecaster that uses existing market odds.

    data : pl.DataFrame
        Dataset containing odds and results.

    Returns
    -------
    pl.DataFrame
        Input dataset with market predictions added.
    """
    check_forecaster_column_name_duplication(data, forecaster.name)
    usable = data
    if usable.height == 0:
        return data
    results = name_forecaster_cols(forecaster.predict(usable), forecaster.name)
    return data.join(results, on=ID, how="left")


def run_forecaster(forecaster: Forecaster, data: pl.DataFrame, n_jobs: int = 8) -> pl.DataFrame:
    """Run a forecaster on all partitions of data.

    Parameters
    ----------
    forecaster : Forecaster
        The forecaster to run.
    data : pl.DataFrame
        The match data to predict.
    n_jobs : int, optional
        The number of parallel jobs to use for refitting. Ignored for stateless forecasters.

    Returns
    -------
    pl.DataFrame
        The predictions for all usable rows in data.
    """
    outputs = []
    for _partition, partitioned_data in split_by_partition(data, "league"):
        if isinstance(forecaster, RefitForecaster):
            outputs.append(walk_forward_refit(forecaster, partitioned_data, n_jobs))
        elif isinstance(forecaster, MarketOddsForecaster):
            outputs.append(walk_forward_market(forecaster, partitioned_data))
        else:
            raise InvalidParameterError(f"{forecaster!r} is neither a refit nor a stateless forecaster.")
        
    outputs = pl.concat(outputs)
    if outputs.height != data.height:
        logger.error("Forecaster %s returned dataframe with %d rows instead of %d rows.",
                       forecaster.name, outputs.height, data.height)
        raise InvalidMatchDataError(f"Forecaster {forecaster.name} returned dataframe with {outputs.height} rows instead of {data.height} rows.")
    return outputs.sort(ID)


def full_run(forecasters: list[Forecaster], data: pl.DataFrame, n_jobs: int = 8) -> pl.DataFrame:
    """Run a forecaster on all partitions of data and return the predictions.

    Parameters
    ----------
    forecasters : list[Forecaster]
        The forecasters to run.
    data : pl.DataFrame
        The match data to predict.
    n_jobs : int, optional
        The number of parallel jobs to use for refitting. Ignored for stateless forecasters.

    Returns
    -------
    pl.DataFrame
        The predictions for all usable rows in data.
    """
    updated_data = data
    for forecaster in forecasters:
        logger.info("Running %s", forecaster.name)
        updated_data = run_forecaster(forecaster, updated_data, n_jobs)
    return updated_data


def fit_and_predict(forecaster: RefitForecaster, train: pl.DataFrame, test: pl.DataFrame, cutoff: date, partition: str | None) -> pl.DataFrame:
    """Fits a forecaster on train data and predicts on test data. 

    Parameters
    ----------
    forecaster : RefitForecaster
        Forecaster to fit and predict.
    train : pl.DataFrame
        Dataset to fit on.
    test : pl.DataFrame
        Dataset to predict on.
    cutoff : date
        Cutoff date separating the test and train data.
    partition : str | None
        Parameter to partition the data by, for example league.

    Returns
    -------
    np.ndarray
        Array of forecaster predictions.
    """
    if train.height == 0:
        raise InvalidMatchDataError(f"No training data before {cutoff} for partition {partition}.")
    if test.height == 0:
        raise InvalidMatchDataError(f"No test data to predict after {cutoff} for partition {partition}.")
    if train.height and train["match_date"].max() >= cutoff:
            raise LeakageError(f"{forecaster.name!r}: training data reaches the cutoff {cutoff}.")
    try:
        model = forecaster.fit(train)
    except Exception: # probably narrow this down to a specific exception type later, but for now catch all and log it
        logger.exception("%s partition %s: fit at %s failed (%d training rows). Returning an empty dataset.",
                            forecaster.name, partition, cutoff, train.height)
        return pl.DataFrame({})
    return forecaster.predict(model, test)