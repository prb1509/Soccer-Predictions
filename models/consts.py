# General model constants/hyperparameters. 
XI = 0.0015 # DC time decay
GRID_MAX_GOALS = 15 # max goals for grid
ELO_K = 20.0 # Elo K factor
ELO_HOME_ADVANTAGE = 60.0 # Elo home advantage
ELO_BASELINE = 1500.0 # Baseline elo a new team begins at
PI_LAMBDA = 0.035 # Pi learning rate
PI_GAMMA = 0.7 # Pi learning rate pt2
PI_C = 3.0 # Pi scale factor

# Dataset constants
XG_RESPONSE = "npxG"
XG_PREDICTORS = (f"home_{XG_RESPONSE}", f"away_{XG_RESPONSE}")
FIRST_XG_SEASON = 2020
ID = "match_id"

# Prediction types
MARKETS =  {"1x2": "1x2", "ou25": "ou_2p5"}
MARKET_COLS = {"1x2": ("home_win", "draw", "away_win"), "ou25": ("under25", "over25")}
PREDICTIONS = MARKETS | {"btts": "btts"}