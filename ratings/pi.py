import numpy as np
import polars as pl
from exceptions import InvalidMatchDataError
import logging
from models.consts import PI_C, PI_GAMMA, PI_LAMBDA
logger = logging.getLogger(__name__)

class Pi:
    def __init__(self, gamma:float = PI_GAMMA, 
    lambda_:float = PI_LAMBDA, c:float = PI_C) -> None:
        """Pi system for rating teams based on match outcomes.

        Reference:
        Constantinou, A. C., & Fenton, N. E. (2013). Determining the level of
        ability of football teams by dynamic ratings based on the relative
        discrepancies in scores between adversaries. Journal of Quantitative
        Analysis in Sports, 9(1), 37-50. https://doi.org/10.1515/jqas-2012-0036

        Default hyperparameters (gamma=0.7, lambda_=0.035, c=3) are taken from
        the original paper's optimized values on EPL data.

        Parameters
        ----------
        gamma : float, optional
            Learning rate which determines to what extent the newly
            acquired information based on home performance influences a team's
            away rating and vice versa, by default 0.7
        lambda_ : float, optional
            Learning rate which determines the impact of the goal difference on the rating update, by default 0.035
        c : float, optional
            Scale parameter for the goal difference calculation and error, by default 3
        """
        self.home_ratings = {}
        self.away_ratings = {}
        self.gamma = gamma
        self.lambda_ = lambda_
        self.c = c
        self._fitted = False
        logger.info("Initialized %s(gamma=%s, lambda_=%s, c=%s)", type(self).__name__, self.gamma, self.lambda_, self.c)


    def goal_difference_home(self, home_rating: float) -> float:
        """Calculates the goal difference for the home team against an average opponent based on its rating.

        Parameters
        ----------
        home_rating : float
            Home team's rating.

        Returns
        -------
        float
            Expected goal difference for the home team.
        """
        if home_rating < 0:
            gd = -(10**np.abs((home_rating) / self.c) - 1)
        else:
            gd = 10**(home_rating / self.c) - 1
        return gd


    def goal_difference_away(self, away_rating: float) -> float:
        """Calculates the goal difference for the away team against an average opponent based on its rating.

        Parameters
        ----------
        away_rating : float
            Away team's rating.

        Returns
        -------
        float
            Expected goal difference for the away team.
        """
        if away_rating < 0:
            gd = -(10**np.abs((away_rating) / self.c) - 1)
        else:
            gd = 10**(away_rating / self.c) - 1
        return gd


    def expected_goal_difference(self, home_rating: float, away_rating: float) -> float:
        """Calculates the expected goal difference between two teams based on their ratings.

        Parameters
        ----------
        home_rating : float
            Home team's rating.
        away_rating : float
            Away team's rating.

        Returns
        -------
        float
            Expected goal difference between the two teams.
        """
        home_gd = self.goal_difference_home(home_rating)
        away_gd = self.goal_difference_away(away_rating)
        return home_gd - away_gd


    def update_rating(self, home_ratings: list[float], away_ratings: list[float], actual_gd: float, expected_gd: float) -> tuple[list[float], list[float]]:
        """Updates the ratings of the home and away teams based on the actual and expected goal differences.

        Parameters
        ----------
        home_ratings : list[float]
            List containing the home team's home and away ratings in that order.
        away_ratings : list[float]
            List containing the away team's home and away ratings in that order.
        actual_gd : float
            Actual goal difference.
        expected_gd : float
            Expected goal difference.

        Returns
        -------
        tuple[list[float], list[float]]
            Updated ratings for the home and away teams.
        """
        delta = self.lambda_ * self.psi(actual_gd - expected_gd)
        home_ratings[0] += delta
        home_ratings[1] += self.gamma * delta
        away_ratings[1] -= delta
        away_ratings[0] -= self.gamma * delta
        return home_ratings, away_ratings
    

    def psi(self, error: float):
        return self.c * np.log10(1 + abs(error)) * np.sign(error)


    def ensure_team(self, team: str, home_rating: float = 0.0, away_rating: float = 0.0) -> None:
        """Adds a team with the given ratings if it has none yet.

        Parameters
        ----------
        team : str
            Team name.
        home_rating : float, optional
            Starting home rating, by default 0.0 (league average).
        away_rating : float, optional
            Starting away rating, by default 0.0 (league average).
        """
        self.home_ratings.setdefault(team, home_rating)
        self.away_ratings.setdefault(team, away_rating)


    def update_match(self, home_team: str, away_team: str, home_goals: int, away_goals: int) -> None:
        """Updates both teams' home and away ratings from one result.
        Both teams must already have ratings (see ensure_team).

        Parameters
        ----------
        home_team : str
            Home team name.
        away_team : str
            Away team name.
        home_goals : int
            Goals scored by the home team.
        away_goals : int
            Goals scored by the away team.
        """
        expected_gd = self.expected_goal_difference(self.home_ratings[home_team], self.away_ratings[away_team])
        updated_home, updated_away = self.update_rating(
            [self.home_ratings[home_team], self.away_ratings[home_team]],
            [self.home_ratings[away_team], self.away_ratings[away_team]],
            home_goals - away_goals, expected_gd)
        self.home_ratings[home_team], self.away_ratings[home_team] = updated_home
        self.home_ratings[away_team], self.away_ratings[away_team] = updated_away


    def reset_ratings(self) -> None:
        """Resets the ratings for all teams.
        """
        self.home_ratings = {}
        self.away_ratings = {}
        self._fitted = False

    
    def update_dataframe(self, data:pl.DataFrame, team_col:str = "home_team", opponent_col:str = "away_team") -> pl.DataFrame:
        """Updates the DataFrame with home and away pi ratings for each match.

        Parameters
        ----------
        data : pl.DataFrame
            DataFrame containing match data with home and away teams.
        team_col : str, optional
            Column name for the home team, by default "home_team"
        opponent_col : str, optional
            Column name for the away team, by default "away_team"

        Returns
        -------
        pl.DataFrame
            DataFrame with updated Pi ratings.
        """
        if "match_date" not in data.columns or not data["match_date"].is_sorted():
            raise InvalidMatchDataError("update_dataframe needs data sorted by match_date; ratings are updated in row order.")
        home_pi = []
        away_pi = []
        if self._fitted:
            logger.warning("Pi ratings have already been fitted. Resetting ratings before updating DataFrame.")
            self.reset_ratings()

        for row in data.iter_rows(named=True):
            home_team = row[team_col]
            away_team = row[opponent_col]
            self.ensure_team(home_team)
            self.ensure_team(away_team)
            home_pi.append(self.home_ratings[home_team])
            away_pi.append(self.away_ratings[away_team])
            if row["home_goals"] is None or row["away_goals"] is None:
                continue
            self.update_match(home_team, away_team, row["home_goals"], row["away_goals"])

        self._fitted = True
        return data.with_columns(
            pl.Series("home_pi", home_pi),
            pl.Series("away_pi", away_pi))