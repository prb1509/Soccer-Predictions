from scipy.optimize import minimize
from scipy.special import gammaln, xlogy
import numpy as np
import polars as pl
from datetime import datetime, date
from exceptions import (OptimizationError, InvalidParameterError, InvalidMatchDataError,
                        ModelNotFittedError)
from models.score_grid import independent_poisson_grids
import logging
logger = logging.getLogger(__name__)

class DixonColes:
    def __init__(self, fit_options: dict | None = None,
                 rho_init: float | None = None,
                 rho_bound: float | None = None,
                 response: tuple[str, str] = ("home_goals", "away_goals")) -> None:
        """Initialize the model configuration.

        Parameters
        ----------
        fit_options : dict | None, optional
            Options forwarded to the optimizer: scipy.optimize.minimize; by default None
        rho_init : float | None, optional
            Initial value for the rho parameter, by default None
        rho_bound : float | None, optional
            Lower bound for the rho parameter, by default None
        response : tuple[str, str], optional
            Home and away columns the model is fitted to, by default
            ("home_goals", "away_goals"). Any non-negative per-team
            quantity works, e.g. non-penalty xG, in which case the
            fitted rates are expected xG rather than expected goals;
            see fit for what changes.
        """
        if fit_options is None:
            self.fit_options = {"disp": True, "maxiter": 1000}
        else:
            self.fit_options = fit_options

        self.response = tuple(response)

        if rho_init is None:
            self.rho_init = -0.05
        else:
            self.rho_init = rho_init

        if rho_bound is None:
            self.rho_bound = -0.5
        elif rho_bound >= 0:
            raise InvalidParameterError("rho_bound must be negative.")
        else:
            self.rho_bound = rho_bound


    def fit(self, data: pl.DataFrame, reference_date: datetime | date | None = None,
            xi: float = 0, rng: np.random.Generator | None = None) -> None:
        """Fit the Dixon-Coles model to historical match data.
        Estimates per-team attack and defense ratings along with the
        home advantage parameter (gamma) and the low-score
        correlation parameter (rho) by maximizing the (potentially
        time-weighted) Dixon-Coles log-likelihood via 
        constrained (sum of attack parameters = 0) optimization.

        A non-integer response (xG, say) is fitted by the same
        Poisson log-likelihood read as a quasi-likelihood: its
        estimating equations only ever use (response - rate), so the
        fit stays valid for any continuous non-negative response. Two
        things do not carry over and are switched off automatically
        whenever the response is not integer-valued: the tau
        low-score correction, whose cells are the exact scorelines
        0-0, 1-0, 0-1 and 1-1, so rho is held at 0; and
        predict/predict_grid, since a Poisson distribution over xG
        values is not a scoreline distribution. What remains is
        expected_goals, which returns the fitted rates, and the
        attack and defense ratings.

        Parameters
        ----------
        data : pl.DataFrame
            Match results containing at least the columns
            "home_team", "away_team", "match_date" and the two
            response columns.
        reference_date : datetime | date | None, optional
            Date from which time-decay weights are computed.
            The default, None, sets this to the latest match date in 
            the training data.
        xi : float, optional
            Time-decay rate controlling how quickly older matches
            lose influence. xi=0 disables decay which is enabled
            by default.
        rng : np.random.Generator | None, optional
            Source of randomness for the optimizer's starting point.
            Pass a seeded generator for reproducible fits. The default,
            None, uses a fresh unseeded generator.
        """
        logger.info("Fitting Dixon-Coles model with xi=%f", xi)
        self._store_response(data)
        self._store_team_info(data)
        if reference_date is None:
            reference_date = max(data["match_date"])
        self._compute_time_decay_weights(reference_date, xi, data)
        raw_result = self._optimize_parameters(data, rng=rng)
        self.team_ratings, self.gamma, self.rho = self._clean_raw_result(raw_result)
        self.result = self.team_ratings | {"gamma": self.gamma, "rho": self.rho}
        logger.debug("Fitted model parameters: %s", self.result)


    def predict(self, home_team: str, away_team: str,
                max_goals: int = 15) -> tuple[float, float, float]:
        """Predict outcome probabilities for a single fixture.
        Derived from the scoreline distribution returned by
        predict_grid: home win is every cell with more home goals,
        draw the diagonal, away win every cell with more away goals.
        Teams that were not present in the training data are assumed
        to be newly promoted teams and thus fall back to the average
        rating of the weakest rated teams.

        Parameters
        ----------
        home_team : str
            Name of the home team
        away_team : str
            Name of the away team
        max_goals : int, optional
            Size of the score grid, see predict_grid, by default 15

        Returns
        -------
        tuple[float, float, float]
            Probabilities of a home win, draw, and away win,
            respectively; sum to 1.
        """
        grid = self.predict_grid(home_team, away_team, max_goals=max_goals)
        prob_home = float(np.tril(grid, -1).sum())
        prob_draw = float(np.trace(grid))
        prob_away = float(np.triu(grid, 1).sum())
        logger.debug("Predicted probabilities: %s, %s, %s", prob_home, prob_draw, prob_away)
        return prob_home, prob_draw, prob_away


    def predict_grid(self, home_team: str, away_team: str,
                     max_goals: int = 15) -> np.ndarray:
        """Predict the scoreline distribution for a single fixture.
        Combines the fitted attack/defense ratings for both teams
        with the home advantage and rho parameters to compute
        expected goals for each side, then builds the
        Dixon-Coles-adjusted Poisson joint distribution of goals.

        Parameters
        ----------
        home_team : str
            Name of the home team
        away_team : str
            Name of the away team
        max_goals : int, optional
            Index of the last row/column of the grid, which holds
            "max_goals or more" goals so the grid sums to 1 without
            truncation, by default 15. Must be at least 2 so the
            low-score cells tau adjusts are exact counts.

        Returns
        -------
        np.ndarray
            Array of shape (max_goals + 1, max_goals + 1) where
            entry [i, j] is P(home goals = i, away goals = j).
        """
        if max_goals < 2:
            logger.error("Invalid max_goals parameter: %d. Must be at least 2.", max_goals)
            raise InvalidParameterError("max_goals must be at least 2.")
        if not getattr(self, "discrete_response", True):
            logger.error("predict_grid called on a model fitted to the continuous response %s.", self.response)
            raise InvalidParameterError(
                f"This model was fitted to {list(self.response)}, which is not a goal count, so its rates "
                "do not define a scoreline distribution. Use expected_goals for the fitted rates.")
        lambda_home, lambda_away = self.expected_goals(home_team, away_team)
        return self._score_grid(lambda_home, lambda_away, self.rho, max_goals)


    def expected_goals(self, home_team: str, away_team: str) -> tuple[float, float]:
        """Expected goals (Poisson rates) for a single fixture.

        Parameters
        ----------
        home_team : str
            Name of the home team
        away_team : str
            Name of the away team

        Returns
        -------
        tuple[float, float]
            Expected home goals and expected away goals.
        """
        if not hasattr(self, "team_ratings"):
            logger.error("Model has not been fitted yet. Call fit() before predict(). Model is missing team_ratings.")
            raise ModelNotFittedError("Model must be fitted before making predictions.")
        if not hasattr(self, "gamma"):
            logger.error("Model has not been fitted yet. Call fit() before predict(). Model is missing gamma.")
            raise ModelNotFittedError("Model must be fitted before making predictions.")
        if not hasattr(self, "rho"):
            logger.error("Model has not been fitted yet. Call fit() before predict(). Model is missing rho.")
            raise ModelNotFittedError("Model must be fitted before making predictions.")
        home_ratings = self.get_team_rating(home_team)
        away_ratings = self.get_team_rating(away_team)

        lambda_home = float(np.exp(home_ratings["attack"] + away_ratings["defense"] + self.gamma))
        lambda_away = float(np.exp(away_ratings["attack"] + home_ratings["defense"]))
        return lambda_home, lambda_away


    def _tau(self, home_goals: np.ndarray, away_goals: np.ndarray,
             lambda_home: np.ndarray, lambda_away: np.ndarray,
             rho: float) -> np.ndarray:
        """Compute the Dixon-Coles low-score adjustment factor.

        Applies the correlation correction tau(x, y) that adjusts
        the independent-Poisson probability for the four low-scoring
        outcomes (0-0, 1-0, 0-1, 1-1), where goal dependence between
        the two teams is strongest. All other scorelines have
        tau = 1.

        Parameters
        ----------
        home_goals : np.ndarray
            Home team's goals per match.
        away_goals : np.ndarray
            Away team's goals per match.
        lambda_home : np.ndarray
            Expected home goals (Poisson rate, not xG) per match.
        lambda_away : np.ndarray
            Expected away goals (Poisson rate, not xG) per match.
        rho : float
            Correlation parameter for the Dixon-Coles adjustment.

        Returns
        -------
        np.ndarray
            Tau adjustment factor for each match, floored at a small
            positive value (1e-10) to avoid taking the log of a
            non-positive number downstream.
        """
        tau = np.ones_like(home_goals, dtype=float)
        m = (home_goals == 0) & (away_goals == 0)
        tau[m] = 1 - lambda_home[m] * lambda_away[m] * rho

        m = (home_goals == 0) & (away_goals == 1)
        tau[m] = 1 + lambda_home[m] * rho

        m = (home_goals == 1) & (away_goals == 0)
        tau[m] = 1 + lambda_away[m] * rho

        m = (home_goals == 1) & (away_goals == 1)
        tau[m] = 1 - rho

        return np.maximum(tau, 1e-10)


    def _dtau_drho(self, home_goals: np.ndarray, 
                   away_goals: np.ndarray, lambda_home: np.ndarray, 
                   lambda_away: np.ndarray, tau: np.ndarray) -> float:
        """Gradient contribution of the tau term with respect to rho.

        For each match, computes d(log tau)/d(rho), restricted to
        the four low-score cells where tau differs from 1 (the
        derivative is 0 elsewhere).
        Subsequently, each contribution is weighted by the
        corresponding time-decay weight.
        The contributions are summed over all matches.

        Parameters
        ----------
        home_goals : np.ndarray
            Observed home goals per match.
        away_goals : np.ndarray
            Observed away goals per match.
        lambda_home : np.ndarray
            Expected home goals (Poisson rate, not xG) per match.
        lambda_away : np.ndarray
            Expected away goals (Poisson rate, not xG) per match.
        tau : np.ndarray
            Tau adjustment factor per match.

        Returns
        -------
        float
            Gradient of log(tau) with respect to rho.
        """
        d_tau_drho = np.zeros_like(home_goals, dtype=float)

        m = (home_goals == 0) & (away_goals == 0)
        d_tau_drho[m] = -lambda_home[m] * lambda_away[m] * self.delta_time_weights[m] / tau[m]

        m = (home_goals == 0) & (away_goals == 1)
        d_tau_drho[m] = lambda_home[m] * self.delta_time_weights[m] / tau[m]

        m = (home_goals == 1) & (away_goals == 0)
        d_tau_drho[m] = lambda_away[m] * self.delta_time_weights[m] / tau[m]

        m = (home_goals == 1) & (away_goals == 1)
        d_tau_drho[m] = -self.delta_time_weights[m] / tau[m]

        return np.sum(d_tau_drho)


    def _dtau_dgamma(self, home_goals: np.ndarray, away_goals: np.ndarray, 
                     lambda_home: np.ndarray, lambda_away: np.ndarray, 
                     rho: float, tau: np.ndarray) -> float:
        """Gradient contribution of the tau term with respect to gamma.

        Only the (0,0) and (0,1) scoreline cells depend on gamma
        (which enters only through lambda_home), so the derivative
        is 0 elsewhere. Contributions are weighted by the time-decay
        weights and summed over all matches.

        Parameters
        ----------
        home_goals : np.ndarray
            Observed home goals per match.
        away_goals : np.ndarray
            Observed away goals per match.
        lambda_home : np.ndarray
            Expected home goals (Poisson rate, not xG) per match.
        lambda_away : np.ndarray
            Expected away goals (Poisson rate, not xG) per match.
        rho : float
            Correlation parameter.
        tau : np.ndarray
            Tau adjustment factor per match.

        Returns
        -------
        float
            Gradient of log(tau) with respect to gamma.
        """
        d_tau_dgamma = np.zeros_like(home_goals, dtype=float)

        m = (home_goals == 0) & (away_goals == 0)
        d_tau_dgamma[m] = -lambda_home[m] * lambda_away[m] * rho * self.delta_time_weights[m] / tau[m]

        m = (home_goals == 0) & (away_goals == 1)
        d_tau_dgamma[m] = lambda_home[m] * rho * self.delta_time_weights[m] / tau[m]

        return np.sum(d_tau_dgamma)


    def _dtau_dalpha(self, team: str, lambda_home: np.ndarray, lambda_away: np.ndarray,
                     home_goals: np.ndarray, away_goals: np.ndarray, rho: float,
                     tau: np.ndarray) -> float:
        """Gradient contribution of the tau term with respect to a team's attack rating.

        Sums d(log tau)/d(alpha_team) over every match involving
        said team (as either the home or away side), restricted to the
        low-score cells where tau != 1, weighted by the time-decay
        weights.

        Parameters
        ----------
        team : str
            Team name.
        lambda_home : np.ndarray
            Expected home goals (Poisson rate, not xG) per match.
        lambda_away : np.ndarray
            Expected away goals (Poisson rate, not xG) per match.
        home_goals : np.ndarray
            Observed home goals per match.
        away_goals : np.ndarray
            Observed away goals per match.
        rho : float
            Correlation parameter.
        tau : np.ndarray
            Tau adjustment factor per match.

        Returns
        -------
        float
            Time-weighted sum of d(log tau)/d(alpha_team) over all
            matches involving said team.
        """
        d_tau_dalpha = np.zeros_like(home_goals, dtype=float)
        home_mask, away_mask = self._make_team_mask(team)

        m = (home_goals == 0) & (away_goals == 0) & (home_mask | away_mask)
        d_tau_dalpha[m] = -lambda_home[m] * lambda_away[m] * rho * self.delta_time_weights[m] / tau[m]   

        m = (home_goals == 0) & (away_goals == 1) & home_mask
        d_tau_dalpha[m] = lambda_home[m] * rho * self.delta_time_weights[m] / tau[m]  

        m = (home_goals == 1) & (away_goals == 0) & away_mask
        d_tau_dalpha[m] = lambda_away[m] * rho * self.delta_time_weights[m] / tau[m]  

        return np.sum(d_tau_dalpha)


    def _dtau_dbeta(self, team: str, 
                    lambda_home: np.ndarray, lambda_away: np.ndarray,
                    home_goals: np.ndarray, away_goals: np.ndarray, 
                    rho: float, tau: np.ndarray) -> float:
        """
        Gradient contribution of the tau term with respect to a team's defense rating.

        Sums d(log tau)/d(beta_team) over every match involving
        said team (as either the home or away side), restricted to the
        low-score cells where tau != 1, weighted by the time-decay
        weights.

        Parameters
        ----------
        team : str
            Team name.
        lambda_home : np.ndarray
            Expected home goals (Poisson rate, not xG) per match.
        lambda_away : np.ndarray
            Expected away goals (Poisson rate, not xG) per match.
        home_goals : np.ndarray
            Observed home goals per match.
        away_goals : np.ndarray
            Observed away goals per match.
        rho : float
            Correlation parameter.
        tau : np.ndarray
            Tau adjustment factor per match.

        Returns
        -------
        float
            Time-weighted sum of d(log tau)/d(beta_team) over all
            matches involving said team.
        """
        d_tau_dbeta = np.zeros_like(home_goals, dtype=float)
        home_mask, away_mask = self._make_team_mask(team)

        m = (home_goals == 0) & (away_goals == 0) & (home_mask | away_mask)
        d_tau_dbeta[m] = -lambda_home[m] * lambda_away[m] * rho * self.delta_time_weights[m] / tau[m]  

        m = (home_goals == 0) & (away_goals == 1) & away_mask
        d_tau_dbeta[m] = lambda_home[m] * rho * self.delta_time_weights[m] / tau[m]

        m = (home_goals == 1) & (away_goals == 0) & home_mask
        d_tau_dbeta[m] = lambda_away[m] * rho * self.delta_time_weights[m] / tau[m]

        return np.sum(d_tau_dbeta)


    def _dlogpoiss_dalpha(self, team: str, 
                          lambda_home: np.ndarray, 
                          lambda_away: np.ndarray,
                          home_goals: np.ndarray, 
                          away_goals: np.ndarray) -> float:
        """Gradient contribution of the Poisson term with respect to a team's attack rating.

        Since lambda_home = exp(attack_home + defense_away + gamma)
        and lambda_away = exp(attack_away + defense_home),
        d(log-Poisson)/d(alpha_team) equals (goals - lambda) in
        whichever role 'team' supplies the attack term for that
        match (home goals when 'team' plays at home, away goals
        when 'team' plays away). Contributions are weighted by the
        time-decay weights and summed over all matches involving
        'team'.

        Parameters
        ----------
        team : str
            Team name.
        lambda_home : np.ndarray
            Expected home goals (Poisson rate, not xG) per match.
        lambda_away : np.ndarray
            Expected away goals (Poisson rate, not xG) per match.
        home_goals : np.ndarray
            Observed home goals per match.
        away_goals : np.ndarray
            Observed away goals per match.

        Returns
        -------
        float
            Gradient contribution of the Poisson term with respect to the specified team's attack rating.
        """
        d_logpoiss_dalpha = np.zeros_like(home_goals, dtype=float)
        home_mask, away_mask = self._make_team_mask(team)

        d_logpoiss_dalpha[home_mask] = (home_goals[home_mask] - lambda_home[home_mask]) * self.delta_time_weights[home_mask]
        d_logpoiss_dalpha[away_mask] = (away_goals[away_mask] - lambda_away[away_mask]) * self.delta_time_weights[away_mask]
        return np.sum(d_logpoiss_dalpha)


    def _dlogpoiss_dbeta(self, team: str, 
                         lambda_home: np.ndarray, 
                         lambda_away: np.ndarray,
                         home_goals: np.ndarray, away_goals: np.ndarray) -> float:
        """Gradient contribution of the Poisson term with respect to a team's defense rating.

        A team's defense parameter enters its opponent's expected
        goals (beta_team affects lambda_away when 'team' is at home,
        and lambda_home when 'team' is away), so the derivative
        equals (opponent_goals - opponent_lambda) for matches
        involving 'team', weighted by the time-decay weights and
        summed.

        Parameters
        ----------
        team : str
            Team name.
        lambda_home : np.ndarray
            Expected home goals (Poisson rate, not xG) per match.
        lambda_away : np.ndarray
            Expected away goals (Poisson rate, not xG) per match.
        home_goals : np.ndarray
            Observed home goals per match.
        away_goals : np.ndarray
            Observed away goals per match.

        Returns
        -------
        float
            Gradient contribution of the Poisson term with respect to the specified team's defense rating.
        """
        d_logpoiss_dbeta = np.zeros_like(home_goals, dtype=float)
        home_mask, away_mask = self._make_team_mask(team)

        d_logpoiss_dbeta[away_mask] = (home_goals[away_mask] - lambda_home[away_mask]) * self.delta_time_weights[away_mask]
        d_logpoiss_dbeta[home_mask] = (away_goals[home_mask] - lambda_away[home_mask]) * self.delta_time_weights[home_mask]
        return np.sum(d_logpoiss_dbeta)


    def _dlogpoiss_dgamma(self, lambda_home: np.ndarray, 
                          home_goals: np.ndarray) -> float:
        """Gradient contribution of the Poisson term with respect to gamma.

        Since gamma only enters lambda_home, d(log-Poisson)/d(gamma)
        equals (home_goals - lambda_home) for every match, weighted
        by the time-decay weights and summed.

        Parameters
        ----------
        lambda_home : np.ndarray
            Expected home goals (Poisson rate, not xG) per match.
        home_goals : np.ndarray
            Observed home goals per match.

        Returns
        -------
        float
            Gradient contribution of the Poisson term with respect to the gamma parameter.
        """
        d_logpoiss_dgamma = home_goals - lambda_home
        return np.sum(d_logpoiss_dgamma * self.delta_time_weights)


    def _log_likelihood(self, params: np.ndarray, 
                        data: pl.DataFrame) -> float:
        """Compute the negative time-weighted Dixon-Coles log-likelihood.

        Unpacks the flat parameter vector into attack, defense,
        gamma, and rho, derives (Poisson rate) expected goals for 
        each match, and evaluates the Dixon-Coles 
        log-likelihood (Poisson log-pmf plus the tau low-score correction).
        This is weighted by the Dixon Coles xi parameter.

        Parameters
        ----------
        params : np.ndarray
            Flat parameter vector of length 2 * n_teams + 2:
            attack ratings, defense ratings, gamma, and rho, in that order.
        data : pl.DataFrame
            Match data. Unused; the response was cached by fit.

        Returns
        -------
        float
            Negative time-weighted log-likelihood of the data
        """
        attack, defense, gamma, rho = self._unpack_dc_params(params, self.n_teams)
        attack_home, attack_away, defense_home, defense_away = self._map_team_params_to_matches(attack, defense, self.home_teams, self.away_teams, self.teams_indices)
        lambda_home = np.exp(attack_home + defense_away + gamma)
        lambda_away = np.exp(attack_away + defense_home)
        home_response, away_response = self.home_response, self.away_response
        log_likelihood_per_match = (self._log_poisson(home_response, lambda_home)
                                    + self._log_poisson(away_response, lambda_away))
        if self.discrete_response:
            log_likelihood_per_match = log_likelihood_per_match + np.log(
                self._tau(home_response, away_response, lambda_home, lambda_away, rho))
        return -np.sum(self.delta_time_weights * log_likelihood_per_match)


    def _log_likelihood_gradient(self, params: np.ndarray, 
                                 data: pl.DataFrame) -> np.ndarray:
        """Compute the analytic gradient of the negative log-likelihood
         with respect to all parameters.

        Combinines each parameter's Poisson log-likelihood
        derivative with its tau-correction derivative, and is passed 
        for use as the 'jac' argument to scipy.optimize.minimize.

        Parameters
        ----------
        params : np.ndarray
            Flat parameter vector of length 2 * n_teams + 2:
            attack ratings, defense ratings, gamma, and rho, in that order.
        data : pl.DataFrame
            Match data. Unused; the response was cached by fit.

        Returns
        -------
        np.ndarray
            Analytic gradient of the negative log-likelihood with
            respect to all parameters. Has same shape as params.
            The rho entry is 0 for a continuous response, which
            leaves rho at its (pinned) starting value of 0.
        """
        attack, defense, gamma, rho = self._unpack_dc_params(params, self.n_teams)
        attack_home, attack_away, defense_home, defense_away = self._map_team_params_to_matches(attack, defense, self.home_teams, self.away_teams, self.teams_indices)
        lambda_home = np.exp(attack_home + defense_away + gamma)
        lambda_away = np.exp(attack_away + defense_home)
        home_goals, away_goals = self.home_response, self.away_response
        gradient = np.zeros(len(params))
        grad_gamma = self._dlogpoiss_dgamma(lambda_home, home_goals)
        for idx, team in enumerate(self.teams_indices):
            gradient[idx] = self._dlogpoiss_dalpha(team, lambda_home, lambda_away, home_goals, away_goals)
            gradient[idx + self.n_teams] = self._dlogpoiss_dbeta(team, lambda_home, lambda_away, home_goals, away_goals)
        if self.discrete_response:
            tau = self._tau(home_goals, away_goals, lambda_home, lambda_away, rho)
            gradient[-1] = self._dtau_drho(home_goals, away_goals, lambda_home, lambda_away, tau)
            grad_gamma += self._dtau_dgamma(home_goals, away_goals, lambda_home, lambda_away, rho, tau)
            for idx, team in enumerate(self.teams_indices):
                gradient[idx] += self._dtau_dalpha(team, lambda_home, lambda_away, home_goals, away_goals, rho, tau)
                gradient[idx + self.n_teams] += self._dtau_dbeta(team, lambda_home, lambda_away, home_goals, away_goals, rho, tau)
        gradient[-2] = grad_gamma
        return -gradient


    def _optimize_parameters(self, data: pl.DataFrame,
                             require_convergence: bool = True,
                             rng: np.random.Generator | None = None) -> np.ndarray:
        """Fit model parameters via constrained maximum-likelihood optimization.
        Initializes attack/defense ratings from a small random
        normal distribution, gamma at 0.1, and rho at
        self.rho_init, then minimizes the negative Dixon-Coles
        log-likelihood subject to the constraint (required for uniqueness) 
        that attack ratings sum to zero (for identifiability).
        Per-parameter bounds are also enforced for numerical stability.

        Parameters
        ----------
        data : pl.DataFrame
            Match data used to evaluate the log-likelihood and its gradient.
        require_convergence : bool, optional
            If True, raise an OptimizationError if the optimizer fails to converge.
        rng : np.random.Generator | None, optional
            Source of randomness for the initial parameters. The
            default, None, uses a fresh unseeded generator.

        Returns
        -------
        np.ndarray
            Optimized flat parameter vector 
            (attack, defense, gamma,rho).
            Returned by scipy.optimize.minimize.
        """
        logger.info("Starting optimization of Dixon-Coles model parameters.")
        if rng is None:
            rng = np.random.default_rng()
        initial_params = rng.random(2 * self.n_teams + 2)  # attack, defense, home_advantage, rho
        initial_params[:self.n_teams] = rng.normal(0, 0.1, self.n_teams)
        initial_params[self.n_teams:2 * self.n_teams] = rng.normal(0, 0.1, self.n_teams)
        initial_params[2 * self.n_teams] = 0.1
        initial_params[-1] = self.rho_init if self.discrete_response else 0.0
        constraint = {"type": "eq",
                      "fun": lambda params: np.sum(params[:self.n_teams])}
        rho_bounds = (self.rho_bound, 0) if self.discrete_response else (0.0, 0.0)
        bounds = ([(-1.5, 1.5)] * self.n_teams +
                  [(-1.5, 1.5)] * self.n_teams +
                  [(0, 0.5)] +
                  [rho_bounds])
        
        result = minimize(self._log_likelihood, initial_params, args=(data), constraints=constraint,
                           options=self.fit_options, bounds=bounds, jac=self._log_likelihood_gradient)
        if not result.success:
            logger.warning("Optimization failed to converge: %s", result.message)
            if require_convergence:
                raise OptimizationError("Failed to converge.")
        return result.x 


    def save_model(self, file_path):
        # Save the model parameters to a file
        # This is a placeholder for the actual saving logic
        raise NotImplementedError("Saving model is not yet implemented")


    def load_model(self, file_path):
        # Load the model parameters from a file
        # This is a placeholder for the actual loading logic
        raise NotImplementedError("Loading model is not yet implemented")


    def _clean_raw_result(self, 
                          raw_result: np.ndarray) -> tuple[dict[str, dict[str, float]], float, float]:
        """Convert the optimizer's flat parameter vector into structured outputs.

        Parameters
        ----------
        raw_result : np.ndarray
            The optimizer's flat parameter vector.

        Returns
        -------
        tuple[dict[str, dict[str, float]], float, float]
            A dictionary mapping each team name to its
            {"attack": ..., "defense": ...} ratings, followed by
            the fitted gamma and rho values.
        """
        team_ratings = dict({})
        for idx, team_name in enumerate(self.teams_indices):
            team_ratings[team_name] = {"attack": float(raw_result[idx]), 
                                       "defense" : float(raw_result[idx + self.n_teams])}
        gamma = float(raw_result[-2])
        rho = float(raw_result[-1])
        return team_ratings, gamma, rho
    

    def show_results(self) -> None:
        """Print a formatted summary of the fitted model.

        Displays each team's attack and defense ratings in an
        aligned table, followed by the fitted home advantage (gamma)
        and correlation (rho) parameters.
        """
        teams = [t for t in self.team_ratings.keys()]

        name_width = max(len(t) for t in teams) + 2

        print("Model: Dixon-Coles")
        print(f"Number of teams: {len(teams)}")
        print()
        print(f"{'Team':<{name_width}}{'Attack':<12}{'Defense':<12}")
        print("-" * (name_width + 24))
        for team in teams:
            attack = self.team_ratings[team]["attack"]
            defense = self.team_ratings[team]["defense"]
            print(f"{team:<{name_width}}{attack:<12.3f}{defense:<12.3f}")
        print("-" * (name_width + 24))
        print(f"Gamma: {self.gamma:.3f}")
        print(f"Rho: {self.rho:.4f}")


    def _store_response(self, data: pl.DataFrame) -> None:
        """Cache the response arrays and whether they are counts.

        A response that is not integer-valued turns off the tau
        correction, pins rho to 0 and blocks predict/predict_grid;
        see fit.

        Parameters
        ----------
        data : pl.DataFrame
            Match data containing the two response columns.

        Raises
        ------
        InvalidMatchDataError
            A response column is missing, or holds a null, NaN or
            negative value.
        """
        missing = [column for column in self.response if column not in data.columns]
        if missing:
            logger.error("Response columns missing from the training data: %s", missing)
            raise InvalidMatchDataError(f"Training data is missing response columns {missing}.")
        home, away = (data[column].to_numpy().astype(float) for column in self.response)
        if np.isnan(home).any() or np.isnan(away).any():
            logger.error("Response columns %s contain nulls or NaNs.", list(self.response))
            raise InvalidMatchDataError(f"Response columns {list(self.response)} contain nulls or NaNs.")
        if (home < 0).any() or (away < 0).any():
            logger.error("Response columns %s contain negative values.", list(self.response))
            raise InvalidMatchDataError(f"Response columns {list(self.response)} contain negative values.")
        self.home_response, self.away_response = home, away
        self.discrete_response = bool(np.all(home == np.rint(home)) and np.all(away == np.rint(away)))
        logger.debug("Response %s is %s", self.response,
                     "integer-valued" if self.discrete_response else "continuous")


    def _store_team_info(self, data: pl.DataFrame) -> None:
        """Cache team indexing and home/away arrays needed for fitting.

        Parameters
        ----------
        data : pl.DataFrame
            Match data containing home_team and away_team columns.
        """
        self.teams_indices = self._map_teams_to_indices(data)
        self.n_teams = len(self.teams_indices)
        self.home_teams = data["home_team"].to_numpy()
        self.away_teams = data["away_team"].to_numpy()


    def _make_team_mask(self, team: str) -> tuple[np.ndarray, np.ndarray]:
        """Build boolean masks identifying a team's home and away matches.

        Parameters
        ----------
        team : str
            The team for which to build masks.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Boolean masks for home and away matches respectively.
        """
        home_mask = (self.home_teams == team)
        away_mask = (self.away_teams == team)   
        return home_mask, away_mask


    def _compute_time_decay_weights(self, 
                                    reference_date: datetime | date,
                                    xi: float, 
                                    data: pl.DataFrame) -> None:
        """Compute and store per-match time-decay weights.

        Parameters
        ----------
        reference_date : datetime | date
            Date from which time-decay weights are computed.
        xi : float
            Decay rate; xi = 0 yields no time decay;
        data : pl.DataFrame
            Match data containing match_date column.
        """
        time_diff = (reference_date - data["match_date"]).dt.total_days()
        self.delta_time_weights = self._phi(xi, time_diff.to_numpy())


    def get_team_rating(self, team: str) -> dict[str, float]:
        """Returns the attack and defense ratings for a team. Teams not
        present in the training data fall back to the average rating of
        the weakest rated teams, without being added to team_ratings.

        Parameters
        ----------
        team : str
            Name of the team

        Returns
        -------
        dict[str, float]
            The team's "attack" and "defense" ratings
        """
        if team in self.team_ratings:
            return self.team_ratings[team]
        attack, defense = self._trimmed_bottom_ratings(n_bottom=5, trim=2)
        return {"attack": attack, "defense": defense}


    def _trimmed_bottom_ratings(self, n_bottom: int = 5,
                                trim: int = 2) -> tuple[float, float]:
        """Get the average attack and defense ratings of the weakest teams, excluding the lowest-rated outliers.

        Parameters
        ----------
        n_bottom : int, optional
            The number of bottom teams to consider, by default 5
        trim : int, optional
            The number of bottom teams to exclude from the average, by default 2

        Returns
        -------
        tuple[float, float]
            The average attack and defense ratings of the weakest teams
        """
        if n_bottom <= trim:
            raise InvalidParameterError("n_bottom must be greater than trim.")
        
        teams = {k: v for k, v in self.team_ratings.items()}

        weakest_attack = np.array([v["attack"] for _, v in sorted(teams.items(), key=lambda kv: kv[1]["attack"])[:n_bottom]])
        weakest_defense = np.array([v["defense"] for _, v in sorted(teams.items(), key=lambda kv: kv[1]["defense"], reverse=True)[:n_bottom]])

        avg_attack = float(weakest_attack[trim:].mean())
        avg_defense = float(weakest_defense[trim:].mean())

        return avg_attack, avg_defense


    def _score_grid(self, lambda_home: float, lambda_away: float,
                    rho: float, max_goals: int = 15) -> np.ndarray:
        """Compute the Dixon-Coles joint scoreline distribution.

        Outer product of the two Poisson marginals, with the tau
        adjustment applied to the four low-score cells. The last
        row/column holds the Poisson tail probability mass (max_goals or more);
        that is, no scoreline probability is dropped. The tau adjustment
        preserves total mass, so the grid should sum to 1 up to floating
        point error and tau's 1e-10 floor; a renormalization is performed
        to remove that residue.

        Parameters
        ----------
        lambda_home : float
            Dixon-Coles expected goals for the home team.
        lambda_away : float
            Dixon-Coles expected goals for the away team.
        rho : float
            Correlation parameter.
        max_goals : int, optional
            Index of the "max_goals or more" row/column, by default 15

        Returns
        -------
        np.ndarray
            Array of shape (max_goals + 1, max_goals + 1) where
            entry [i, j] is P(home goals = i, away goals = j).
        """
        grid = independent_poisson_grids(np.array([lambda_home]), np.array([lambda_away]), max_goals)[0]
        tau = self._tau(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]),
                        np.full(4, lambda_home), np.full(4, lambda_away), rho)
        grid[:2, :2] *= tau.reshape(2, 2)
        return grid / grid.sum()


    @staticmethod
    def _log_poisson(response: np.ndarray, rate: np.ndarray) -> np.ndarray:
        """Poisson log-density, valid for a non-integer response.

        Identical to scipy.stats.poisson.logpmf for integer counts,
        but defined everywhere on the non-negative reals, which
        logpmf is not. The gammaln term does not involve any
        parameter, so it shifts the log-likelihood without affecting
        the fit.

        Parameters
        ----------
        response : np.ndarray
            Observed response per match; must be non-negative.
        rate : np.ndarray
            Expected response (Poisson rate) per match; must be positive.

        Returns
        -------
        np.ndarray
            Log-density per match.
        """
        return xlogy(response, rate) - rate - gammaln(response + 1)


    @staticmethod
    def _phi(xi: float, time_diff: np.ndarray) -> np.ndarray:
        """Calculate the decay function based on the time difference.

        Parameters
        ----------
        xi : float
            Decay rate.
        time_diff : np.ndarray
            Time differences.

        Returns
        -------
        np.ndarray
            Decay weight for each match.
        """
        return np.exp(-xi * time_diff)  


    @staticmethod
    def _map_teams_to_indices(data: pl.DataFrame) -> dict[str, int]:
        """Map team names to indices for parameter estimation

        Parameters
        ----------
        data : pl.DataFrame
            Match data containing "home_team" and "away_team" columns.

        Returns
        -------
        dict[str, int]
            Mapping from team name to index, in alphabetically sorted order.
        """
        teams = pl.concat([data["home_team"], data["away_team"]]).unique()
        team_to_index = {team: idx for idx, team in enumerate(teams.sort())}
        return team_to_index


    @staticmethod
    def _map_team_params_to_matches(attack, defense, home_teams, away_teams, teams_indices):
        """Broadcast per-team parameters onto per-match arrays.

        Parameters
        ----------
        attack : np.ndarray
            Attack strengths for each team indexed by team_indices.
        defense : np.ndarray
            Defense strengths for each team indexed by team_indices.
        home_teams : np.ndarray
            Array of home team names.
        away_teams : np.ndarray
            Array of away team names.
        teams_indices : dict[str, int]
            Mapping from team name to its position in attack and defense.
        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            Per-match arrays: home team's attack rating, away team's
            attack rating, home team's defense rating, and away
            team's defense rating.        
        """
        attack_home = attack[[teams_indices[team] for team in home_teams]]
        defense_home = defense[[teams_indices[team] for team in home_teams]]
        attack_away = attack[[teams_indices[team] for team in away_teams]]
        defense_away = defense[[teams_indices[team] for team in away_teams]]
        return attack_home, attack_away, defense_home, defense_away


    @staticmethod
    def _unpack_dc_params(params: np.ndarray, 
                          n_teams: int) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Split a flat parameter vector into
        attack strengths, defense strengths, gamma, and rho respectively.

        Parameters
        ----------
        params : np.ndarray
            Flat parameter vector of length 2 * n_teams + 2,
            ordered as attack ratings, defense ratings, gamma, then
            rho.
        n_teams : int
            The number of teams the models fits on.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, float, float]
            Unpacked parameters: attack strengths, defense strengths, gamma, and rho.
        """
        attack = params[:n_teams]
        defense = params[n_teams:2 * n_teams]
        gamma = params[2 * n_teams] 
        rho = params[-1]
        return attack, defense, gamma, rho