import polars as pl
import numpy as np
from models.dixon_coles import DixonColes
from exceptions import InvalidParameterError, InvalidMatchDataError
from sklearn.linear_model import PoissonRegressor
from typing import Any
from models.consts import MARKETS, XI, MARKET_COLS, GRID_MAX_GOALS, ID
from validation.scoring import independent_poisson_grids

class Forecaster:
    """Base forecaster class that the other forecasters will inherit from. 
    """
    def __init__(self, name: str) -> None:
        if not name:
            raise InvalidParameterError(f"Forecaster name must be non-empty: {name!r}.")
        self.name = name


class RefitForecaster(Forecaster):
    """Base class for forecasters that need to be refit after a certain number of matches.
    """
    def __init__(self, name: str, refit_after: int = 0) -> None:
        if refit_after < 0:
            raise InvalidParameterError(f"Forecaster {name!r} has negative refit_after {refit_after}.")
        super().__init__(name)
        self.refit_after = refit_after

        
    def fit(self, data: pl.DataFrame) -> Any:
        raise NotImplementedError("RefitForecaster.fit must be implemented in a subclass.")


    def predict(self, model: Any, data: pl.DataFrame) -> pl.DataFrame:
        raise NotImplementedError("RefitForecaster.predict must be implemented in a subclass.")

    
class DixonColesForecaster(RefitForecaster):
    def __init__(self, name: str = "DixonColes", xi: float = XI, refit_after: int = 0, fit_options: dict | None = None, 
                 rho_init: float | None = None, rho_bound: float | None = None, predictors: tuple[str, str] = ("home_goals", "away_goals")) -> None:
        """Dixon-Coles forecaster that fits a Dixon-Coles model to historical match data and predicts score grids for future matches.

        Parameters
        ----------
        name : str, optional
            Forecaster name. By default "DixonColes"
        xi : float, optional
            Time decay parameter, by default XI (constant defined in models.consts)
        refit_after : int, optional
            Number of matches after which to refit the model, by default 0
        fit_options : dict | None, optional
            Options for fitting the model, by default None
        rho_init : float | None, optional
            Initial value for the rho parameter, by default None
        rho_bound : float | None, optional
            Bound for the rho parameter, by default None
        predictors : tuple[str, str], optional
            Predictors for the model, by default ("home_goals", "away_goals")
        """
        super().__init__(name, refit_after=refit_after)
        self.xi = xi
        self.fit_options = fit_options if fit_options is not None else {"disp": False, "maxiter": 1000}
        self.rho_init = rho_init
        self.rho_bound = rho_bound
        self.predictors = predictors


    def fit(self, data: pl.DataFrame) -> DixonColes:
        """Fits a Dixon-Coles model to the provided historical match data.

        Parameters
        ----------
        data : pl.DataFrame
            Historical match data.

        Returns
        -------
        DixonColes
            Fitted Dixon-Coles model.
        """
        model = DixonColes(fit_options=self.fit_options, rho_init=self.rho_init, rho_bound=self.rho_bound, predictors=self.predictors)
        model.fit(data, xi=self.xi)
        return model


    def predict(self, model: DixonColes, data: pl.DataFrame) -> pl.DataFrame:
        """Predict score grids for future matches.

        Parameters
        ----------
        model : DixonColes
            Fitted Dixon-Coles model.
        data : pl.DataFrame
            Future match data.

        Returns
        -------
        pl.DataFrame
            Predicted score grids and model parameters.
        """
        records = []
        grids = []
        usable_data = data.filter(pl.col(self.predictors[0]).is_not_null() & pl.col(self.predictors[1]).is_not_null())
        for match_id, home, away in usable_data.select(ID, "home_team", "away_team").iter_rows():
            lambda_home, lambda_away = model.expected_goals(home, away)
            home_rating = model.get_team_rating(home)
            away_rating = model.get_team_rating(away)
            grids.append(model.predict_grid(home, away, max_goals=GRID_MAX_GOALS).ravel())
            record = {ID: match_id,
                "lambda_home": lambda_home,
                "lambda_away": lambda_away,
                "home_attack": home_rating["attack"],
                "home_defense": home_rating["defense"],
                "away_attack": away_rating["attack"],
                "away_defense": away_rating["defense"],
                "gamma": model.gamma, 
                "rho" : model.rho}
            records.append(record)
        frame = pl.DataFrame(records, schema_overrides={ID: data.schema[ID]})
        if self.grids_are_empty(grids):
            return frame
        else:
            return frame.with_columns(pl.Series("grid", np.stack(grids)))


    @staticmethod
    def grids_are_empty(grids: list) -> bool:
        """Check if goals grid array is empty.

        Parameters
        ----------
        grids : list
            List with each element corresponding to a goal scoring grid.

        Returns
        -------
        bool
            Returns true if grids array is empty.
        """
        return grids == []


class PoissonForecaster(RefitForecaster):
    def __init__(self, name: str, xi: float = XI, refit_after: int = 0, max_iter: int = 1000) -> None:
        """Poisson forecaster that fits a Poisson regression model to historical match data and predicts score grids for future matches.

        Parameters
        ----------
        name : str
            Forecaster name. By default "Poisson"
        xi : float, optional
            Time decay parameter, by default XI
        refit_after : int, optional
            Number of matches after which to refit the model, by default 0
        max_iter : int, optional
            Maximum number of iterations for the Poisson regression, by default 1000
        """
        super().__init__(name, refit_after=refit_after)
        self.xi = xi
        self.max_iter = max_iter


    def get_home_away_features(self, history: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return home and away features for Poisson regression.

        Parameters
        ----------
        history : pl.DataFrame
            Historical match data.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Home and away features for Poisson regression.
        """
        raise NotImplementedError("PoissonForecaster.get_home_away_features must be implemented in a subclass.")

    
    def fit(self, data: pl.DataFrame) -> PoissonRegressor:
        """Fit the Poisson regression model to historical match data.

        Parameters
        ----------
        data : pl.DataFrame
            Historical match data.

        Returns
        -------
        PoissonRegressor
            Fitted Poisson regression model.
        """
        if data.height == 0:
            raise InvalidMatchDataError(f"{self.name!r}: no usable matches.")
        cutoff = data["match_date"].max()
        home, away = self.get_home_away_features(data)
        n = data.height
        # A row of train data should have the following shape:
        # [home_features, 1] for home team and [away_features, 0] for away team
        # 0/1 is for the home advantage intercept term. 
        train_data = np.vstack([np.column_stack([home, np.ones(n)]), np.column_stack([away, np.zeros(n)])])
        goals = np.concatenate([data["home_goals"].to_numpy(), data["away_goals"].to_numpy()])
        days = data.select((cutoff - pl.col("match_date")).dt.total_days()).to_series().to_numpy()
        weights = np.tile(np.exp(-self.xi * days.astype(float)), 2)
        return PoissonRegressor(alpha=0.0, max_iter=self.max_iter).fit(train_data, goals, sample_weight=weights)
 

    def predict(self, model: PoissonRegressor, data: pl.DataFrame) -> pl.DataFrame:
        """Predict score grids for future matches.

        Parameters
        ----------
        model : PoissonRegressor
            Fitted Poisson regression model.
        data : pl.DataFrame
            Future match data.

        Returns
        -------
        pl.DataFrame
            Predicted score grids and model parameters.
        """
        home, away = self.get_home_away_features(data)
        n = data.height
        lambda_home = model.predict(np.column_stack([home, np.ones(n)]))
        lambda_away = model.predict(np.column_stack([away, np.zeros(n)]))
        grids = independent_poisson_grids(lambda_home, lambda_away, GRID_MAX_GOALS).reshape(n, -1)
        coefs = {f"coef_{feature}": np.full(n, model.coef_[j]) for j, feature in enumerate(self.feature_names)}
        return pl.DataFrame({
            ID: data[ID],
            "lambda_home": lambda_home,
            "lambda_away": lambda_away,
            "intercept": np.full(n, model.intercept_),
            **coefs,
            "coef_home": np.full(n, model.coef_[len(self.feature_names)])}).with_columns(pl.Series("grid", grids))

    
class RatingDiffForecaster(PoissonForecaster):
    feature_names = ("rating",)
    
    def __init__(self, name: str, home_col: str, away_col: str, scale: float = 1.0, **kwargs: Any) -> None:
        """Rating difference forecaster that uses the difference between home and away ratings as a feature for Poisson regression.

        Parameters
        ----------
        name : str
            Forecaster name.
        home_col, away_col : str
            Pre-match rating columns, e.g. "home_elo", "away_elo".
        scale : float, optional
            Scale factor for the difference. By default 1.0.
        **kwargs
            See PoissonForecaster.
        """
        super().__init__(name, **kwargs)
        self.home_col = home_col
        self.away_col = away_col
        self.scale = scale
        self.predictors = (home_col, away_col)

 
    def get_home_away_features(self, data: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Get home and away features for Poisson regression based on rating differences.

        Parameters
        ----------
        data : pl.DataFrame
            Historical match data.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Home and away features for Poisson regression.
        """
        diff = data.select([pl.col(self.home_col)]).to_numpy() - data.select([pl.col(self.away_col)]).to_numpy()
        return diff * self.scale, -diff * self.scale
    

class MarketOddsForecaster(Forecaster):

    def __init__(self, name: str = "odds_close", *,
                 markets: tuple[str, ...] = ("1x2", "ou25"),
                 timing: str = "close",
                 method: str = "shin") -> None:
        """Market odds forecaster that removes the bookmaker margin and outputs probabilities.

        Parameters
        ----------
        name : str, optional
            Forecaster name. By default "odds_close"
        markets : tuple[str, ...], optional
            Tuple of markets available, by default ("1x2", "ou25")
        timing : str, optional
            Odds timing; ie, opening or closing line odds. By default "close"
        method : str, optional
            Method to remove bookmaker margin, by default "shin"
        """
        for market in markets:
            if market not in MARKETS.keys():
                raise InvalidParameterError(f"market must be {tuple(MARKETS.keys())}.")
        if timing not in ("open", "close"):
            raise InvalidParameterError("timing must be 'open' or 'close'.")
        if method not in ("shin", "proportional"):
            raise InvalidParameterError("method must be 'shin' or 'proportional'.")
        super().__init__(name)
        self.markets = markets
        self.timing = timing
        self.method = method
        # Can lead to an annoying bug: with how everything else is written, for ou25_odds, 
        # the order of input columns must be under, over not over, under
        self.input_columns =  {market: tuple(f"{odds}_odds_{timing}" for odds in MARKET_COLS[market]) for market in self.markets}

 
    def predict(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Predict probabilities for matches based on market odds.

        Parameters
        ----------
        data : pl.DataFrame
            Match data.

        Returns
        -------
        pl.DataFrame
            Predicted probabilities for future matches.
        """
        result = pl.DataFrame({ID: data[ID]})
        devig = self.shin_probabilities if self.method == "shin" else self.proportional_probabilities
        for market in self.markets:
            odds =  data.select(self.input_columns[market]).to_numpy().astype(float)
            probs = devig(odds)
            valid = ~np.isnan(probs).any(axis=1)
            rows = [row.tolist() if is_valid else None for row, is_valid in zip(probs, valid, strict=True)]
            forecast = pl.Series(MARKETS[market], rows, dtype=pl.List(pl.Float64))
            booksum = (1 / odds).sum(axis=1)
            result = result.with_columns(forecast, 
                                   pl.Series(f"booksum_{market}", booksum),
                                   pl.Series(f"margin_{market}", booksum - 1),
                                   pl.Series(f"hold_{market}", 1 - 1 / booksum))
            result = result.with_columns(pl.col(f"margin_{market}").replace("NaN", None),
                                         pl.col(f"hold_{market}").replace("NaN", None),
                                         pl.col(f"booksum_{market}").replace("NaN", None))
        return result


    @staticmethod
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


    @staticmethod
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