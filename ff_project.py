# %% [markdown]
# CS 4824 NFL WR PPR prediction
# Standalone Python export; run with: python ff_project.py

# %%
from IPython.display import display

# %% [markdown]
# Data Engineering

# %%
import pandas as pd
import nflreadpy as nfl

# Load NFL data from 2016 through 2025
years = list(range(2016, 2026))

player_stats = nfl.load_player_stats(years).to_pandas()
ngs = nfl.load_nextgen_stats(years, stat_type="receiving").to_pandas()
rosters = nfl.load_rosters(years).to_pandas()
players = nfl.load_players().to_pandas()

# Preserve all positions for team-level calculations
player_stats_all = player_stats.copy()

# %%
import pandas as pd

ngs = ngs[ngs['player_position'] == 'WR']
ngs = ngs[ngs['season_type'] == 'REG']
ngs_grouped = ngs.groupby(['player_gsis_id','season'])
ngs.columns

# %%
print(ngs['week'].value_counts().sort_index())
print(ngs.columns.tolist())

# %%
ngs_season = ngs[ngs['week'] == 0].copy()

print("Season-level rows:", len(ngs_season))

print("Duplicate player-seasons:",
      ngs_season.duplicated(['player_gsis_id', 'season']).sum())

print("Observations by season:")
print(ngs_season.groupby('season').size())

ngs_season[
    [
        'player_display_name',
        'season',
        'targets',
        'receptions',
        'yards',
        'avg_separation',
        'avg_cushion'
    ]
].sort_values('targets', ascending=False).head(10)

# %%
players = players[players['position'] == 'WR']

players = players.drop(
    columns=[
        'suffix', 'headshot', 'jersey_number', 'ngs_status',
        'status', 'latest_team', 'ngs_status_short_description',
        'years_of_experience', 'pff_status', 'draft_team',
        'last_season'
    ],
    errors='ignore'
)

# %%
# Player attributes processing
players = nfl.load_players().to_pandas()

player_columns = [
    'gsis_id',
    'pfr_id',
    'birth_date',
    'height',
    'weight',
    'draft_year',
    'draft_round',
    'draft_pick'
]

players = players[player_columns].copy()

players['birth_date'] = pd.to_datetime(
    players['birth_date'], errors='coerce'
)

players

# %%

# Player season stats processing, end result 1 row per player per season

player_stats = player_stats[player_stats['position'] == 'WR']
player_stats = player_stats[player_stats['season_type'] == 'REG']

# Kept some rushing stats and kick return/punt return as a proxy
# for explosiveness and coach trust, might drop later
keep_columns = [
    "player_id",
    "player_name",
    "player_display_name",
    "position",
    "position_group",
    "season",
    "week",
    "season_type",
    "game_id",
    "team",
    "opponent_team",
    "receptions",
    "targets",
    "receiving_yards",
    "receiving_tds",
    "receiving_fumbles",
    "receiving_fumbles_lost",
    "receiving_air_yards",
    "receiving_yards_after_catch",
    "receiving_first_downs",
    "receiving_epa",
    "receiving_2pt_conversions",
    "receiving_10",
    "receiving_16",
    "receiving_20",
    "receiving_40",
    "racr",
    "target_share",
    "air_yards_share",
    "wopr",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "rushing_fumbles",
    "rushing_fumbles_lost",
    "rushing_first_downs",
    "rushing_epa",
    "rushing_2pt_conversions",
    "rushing_10",
    "rushing_12",
    "rushing_20",
    "rushing_40",
    "special_teams_tds",
    "punt_returns",
    "punt_return_yards",
    "kickoff_returns",
    "kickoff_return_yards",
    "penalties",
    "penalty_yards",
    "fumbles_total",
    "fumbles_lost_total",
    "fantasy_points",
    "fantasy_points_ppr"
]

player_stats = player_stats[keep_columns]

numeric_columns = [
    "receptions",
    "targets",
    "receiving_yards",
    "receiving_tds",
    "receiving_fumbles",
    "receiving_fumbles_lost",
    "receiving_air_yards",
    "receiving_yards_after_catch",
    "receiving_first_downs",
    "receiving_epa",
    "receiving_2pt_conversions",
    "receiving_10",
    "receiving_16",
    "receiving_20",
    "receiving_40",
    "racr",
    "target_share",
    "air_yards_share",
    "wopr",
    "carries",
    "rushing_yards",
    "rushing_tds",
    "rushing_fumbles",
    "rushing_fumbles_lost",
    "rushing_first_downs",
    "rushing_epa",
    "rushing_2pt_conversions",
    "rushing_10",
    "rushing_12",
    "rushing_20",
    "rushing_40",
    "special_teams_tds",
    "punt_returns",
    "punt_return_yards",
    "kickoff_returns",
    "kickoff_return_yards",
    "penalties",
    "penalty_yards",
    "fumbles_total",
    "fumbles_lost_total",
    "fantasy_points",
    "fantasy_points_ppr"
]

non_numeric_columns = [
    "player_name",
    "player_display_name",
    "position",
    "position_group",
    "week",
    "season_type",
    "game_id",
    "team",
    "opponent_team"
]

# Do not sum rate statistics
non_sum_columns = [
    "racr",
    "target_share",
    "air_yards_share",
    "wopr"
]

sum_columns = [
    col for col in numeric_columns
    if col not in non_sum_columns
]

# Sum counting statistics by player and season
player_stats_season_numeric = (
    player_stats
    .groupby(['player_id', 'season'])[sum_columns]
    .sum()
    .reset_index()
)

player_stats_season_categorical = (
    player_stats
    .groupby(['player_id', 'season'])[non_numeric_columns]
    .first()
    .reset_index()
)

player_stats_grouped = pd.merge(
    player_stats_season_numeric,
    player_stats_season_categorical,
    how='inner',
    on=['player_id', 'season']
)

# Count games with a player-stats record
games_played = (
    player_stats
    .groupby(['player_id', 'season'])['game_id']
    .nunique()
    .reset_index(name='games_played')
)

# Add games played to season totals
player_stats_grouped = player_stats_grouped.merge(
    games_played,
    on=['player_id', 'season'],
    how='left'
)

# Calculate fantasy PPR points per game
player_stats_grouped['fantasy_ppg'] = (
    player_stats_grouped['fantasy_points_ppr']
    / player_stats_grouped['games_played']
)

# Remove columns not needed at the season level
player_stats_grouped = player_stats_grouped.drop(
    columns=[
        'week',
        'game_id',
        'opponent_team',
        'position',
        'position_group',
        'season_type'
    ],
    errors='ignore'
)

# Remove WR-seasons where the player appeared for multiple teams
team_counts = (
    player_stats
    .groupby(['player_id', 'season'])['team']
    .nunique()
)

single_team_seasons = (
    team_counts[team_counts == 1]
    .reset_index()[['player_id', 'season']]
)

import numpy as np

player_stats_grouped['racr'] = (
    player_stats_grouped['receiving_yards']
    / player_stats_grouped['receiving_air_yards'].replace(0, np.nan)
)

player_stats_grouped = player_stats_grouped.merge(
    single_team_seasons,
    on=['player_id', 'season'],
    how='inner'
)

print("Remaining WR-seasons:", len(player_stats_grouped))
# Calculate total team targets using all positions
team_targets = (
    player_stats_all[player_stats_all['season_type'] == 'REG']
    .groupby(['season', 'team'])['targets']
    .sum()
    .reset_index(name='team_targets')
)

# Merge team targets into WR season data
player_stats_grouped = player_stats_grouped.merge(
    team_targets,
    on=['season', 'team'],
    how='left'
)

# Calculate each WR's share of team targets
player_stats_grouped['target_share'] = (
    player_stats_grouped['targets']
    / player_stats_grouped['team_targets'].replace(0, np.nan)
)

# Calculate total team air yards using all positions
team_air_yards = (
    player_stats_all[player_stats_all['season_type'] == 'REG']
    .groupby(['season', 'team'])['receiving_air_yards']
    .sum()
    .reset_index(name='team_air_yards')
)

# Merge team air yards into WR season data
player_stats_grouped = player_stats_grouped.merge(
    team_air_yards,
    on=['season', 'team'],
    how='left'
)

# Calculate each WR's share of team air yards
player_stats_grouped['air_yards_share'] = (
    player_stats_grouped['receiving_air_yards']
    / player_stats_grouped['team_air_yards'].replace(0, np.nan)
)

# Calculate Weighted Opportunity Rating (WOPR)
player_stats_grouped['wopr'] = (
    1.5 * player_stats_grouped['target_share']
    + 0.7 * player_stats_grouped['air_yards_share']
)

# Exclude RACR due to unstable values for low-volume receivers
player_stats_grouped = player_stats_grouped.drop(
    columns=['racr'],
    errors='ignore'
)

player_stats_grouped

# %%
# Validate player-season dataset

print("Total rows:", len(player_stats_grouped))

print("Duplicate player-seasons:",
      player_stats_grouped.duplicated(['player_id', 'season']).sum())

print("Missing values:")
print(player_stats_grouped.isna().sum().sort_values(ascending=False).head(15))

# Check ranges of important statistics
check_columns = [
    'games_played',
    'fantasy_ppg',
    'target_share',
    'air_yards_share',
    'wopr'
]

player_stats_grouped[check_columns].describe()

# %%
# Merge player attributes with player-season statistics
player_stats_grouped = player_stats_grouped.merge(
    players.dropna(subset=['gsis_id']),
    left_on='player_id',
    right_on='gsis_id',
    how='left',
    validate='many_to_one'
)

player_stats_grouped = player_stats_grouped.drop(
    columns=['gsis_id']
)

print("Total rows:", len(player_stats_grouped))

print("\nMissing player attributes:")
print(player_stats_grouped[player_columns[1:]].isna().sum())

# %%
# Calculate age at the beginning of each season
season_start = pd.to_datetime(
    player_stats_grouped['season'].astype(str) + '-09-01'
)

player_stats_grouped['age'] = (
    (season_start - player_stats_grouped['birth_date'])
    .dt.days / 365.25
)

# Identify players with missing draft information
player_stats_grouped['draft_info_missing'] = (
    player_stats_grouped['draft_pick'].isna().astype(int)
)

player_stats_grouped[
    ['player_display_name', 'season', 'age', 
     'height', 'weight', 'draft_year', 'draft_round',
     'draft_pick', 'draft_info_missing']
]

# %%
# Extract historical NFL experience
player_experience = (
    rosters[['gsis_id', 'season', 'years_exp']]
    .dropna(subset=['gsis_id'])
    .groupby(['gsis_id', 'season'])['years_exp']
    .max()
    .reset_index()
)

# Merge historical experience
player_stats_grouped = player_stats_grouped.merge(
    player_experience,
    left_on=['player_id', 'season'],
    right_on=['gsis_id', 'season'],
    how='left',
    validate='one_to_one'
)

player_stats_grouped = player_stats_grouped.drop(
    columns=['gsis_id']
)

print("Total rows:", len(player_stats_grouped))
print("Missing experience:", player_stats_grouped['years_exp'].isna().sum())

player_stats_grouped[
    ['player_display_name', 'season', 'age', 'years_exp']
]

# %%
# Fill missing experience using draft year as a fallback
player_stats_grouped['years_exp'] = (
    player_stats_grouped['years_exp'].fillna(
        player_stats_grouped['season']
        - player_stats_grouped['draft_year']
    )
)

print("Missing experience:", 
      player_stats_grouped['years_exp'].isna().sum())

player_stats_grouped[['age', 'years_exp']].describe()

# %%
# Calculate per-game statistics
per_game_columns = [
    'targets',
    'receptions',
    'receiving_yards',
    'receiving_tds',
    'receiving_air_yards',
    'receiving_yards_after_catch',
    'receiving_first_downs',
    'receiving_epa',
    'carries',
    'rushing_yards',
    'fantasy_points_ppr'
]

for col in per_game_columns:
    player_stats_grouped[col + '_per_game'] = (
        player_stats_grouped[col]
        / player_stats_grouped['games_played']
    )

# Remove redundant fantasy PPG column
player_stats_grouped = player_stats_grouped.drop(
    columns=['fantasy_points_ppr_per_game']
)

# Calculate percentage of regular-season games played
player_stats_grouped['games_played_pct'] = (
    player_stats_grouped['games_played']
    / np.where(player_stats_grouped['season'] >= 2021, 17, 16)
)

player_stats_grouped

# %%
# Create a separate dataframe for model preparation
season_data = player_stats_grouped.copy()

# Player identifiers
id_columns = [
    'player_id',
    'player_name',
    'player_display_name',
    'season'
]

# Static player attributes
static_columns = [
    'height',
    'weight',
    'draft_year',
    'draft_round',
    'draft_pick',
    'draft_info_missing'
]

# Attributes that change each year
dynamic_columns = [
    'age',
    'years_exp'
]

# Columns not used directly as model features
exclude_columns = (
    id_columns
    + static_columns
    + dynamic_columns
    + ['birth_date', 'pfr_id', 'team']
)

# Identify historical performance features
performance_columns = [
    col for col in season_data.select_dtypes(include='number').columns
    if col not in exclude_columns
]

print("Performance features:", len(performance_columns))
print(performance_columns)

# %%
# Create one row per player entering a prediction season
model_data = season_data[
    id_columns + static_columns + dynamic_columns
].copy()

model_data = model_data.rename(
    columns={'season': 'prediction_season'}
)

# Shift attributes forward to the upcoming season
model_data['prediction_season'] += 1
model_data['age'] += 1
model_data['years_exp'] += 1

# Add performance from each of the previous three seasons
for lag in [1, 2, 3]:

    historical = season_data[
        ['player_id', 'season'] + performance_columns
    ].copy()

    historical['season'] += lag

    historical = historical.rename(columns={
        'season': 'prediction_season',
        **{col: f'{col}_lag{lag}' for col in performance_columns}
    })

    model_data = model_data.merge(
        historical,
        on=['player_id', 'prediction_season'],
        how='left',
        validate='one_to_one'
    )

print("Dataset shape:", model_data.shape)

model_data[
    [
        'player_display_name',
        'prediction_season',
        'age',
        'years_exp',
        'fantasy_ppg_lag1',
        'fantasy_ppg_lag2',
        'fantasy_ppg_lag3'
    ]
]

# %%
model_data

# %%
# Validate model dataset structure
print("Dataset shape:", model_data.shape)

print("Duplicate player-seasons:",
      model_data.duplicated(
          ['player_id', 'prediction_season']
      ).sum())

print("Duplicate column names:",
      model_data.columns.duplicated().sum())

print("\nObservations by prediction season:")
print(model_data.groupby('prediction_season').size())

# Index original season-level data for comparison
source = season_data.set_index(['player_id', 'season'])

# Verify every historical performance feature
print("\nHistorical feature validation:")

for lag in [1, 2, 3]:

    keys = pd.MultiIndex.from_arrays(
        [
            model_data['player_id'],
            model_data['prediction_season'] - lag
        ],
        names=['player_id', 'season']
    )

    expected = source.reindex(keys)[performance_columns]

    actual = model_data[
        [f'{col}_lag{lag}' for col in performance_columns]
    ]

    expected_values = expected.to_numpy(
        dtype=float, na_value=np.nan
    )

    actual_values = actual.to_numpy(
        dtype=float, na_value=np.nan
    )

    matches = np.isclose(
        expected_values,
        actual_values,
        rtol=0,
        atol=0,
        equal_nan=True
    )

    print(f"Lag {lag} mismatched values: {(~matches).sum()}")
    print(f"Lag {lag} available seasons: {keys.isin(source.index).sum()}")

# %%
# Select numerical model features
features = model_data.drop(columns=[
    'player_id',
    'player_name',
    'player_display_name',
    'prediction_season'
])

# Generate feature quality report
feature_report = pd.DataFrame({
    'missing_count': features.isna().sum(),
    'missing_pct': features.isna().mean() * 100,
    'unique_values': features.nunique(),
    'zero_pct': features.eq(0).sum() / features.count() * 100,
    'min': features.min(),
    'max': features.max(),
    'mean': features.mean(),
    'std': features.std()
})

print("Constant features:")
print(feature_report[feature_report['unique_values'] <= 1])

print("\nNearly constant features (95%+ zero):")
print(feature_report[feature_report['zero_pct'] >= 95])

print("\nFeatures with infinite values:")
print(features.columns[np.isinf(features).any()  ].tolist())

print("\nHighly correlated feature pairs:")
corr = features.corr().abs()

upper = corr.where(
    np.triu(np.ones(corr.shape), k=1).astype(bool)
)

high_corr = upper.stack()
high_corr = high_corr[high_corr >= 0.95]

print(high_corr.sort_values(ascending=False))

feature_report.sort_values('missing_pct', ascending=False)

# %%
# Calculate actual PPR fantasy points per game
target_data = (
    player_stats_all[
        (player_stats_all['position'] == 'WR') &
        (player_stats_all['season_type'] == 'REG')
    ]
    .groupby(['player_id', 'season'])
    .agg(
        total_ppr=('fantasy_points_ppr', 'sum'),
        games_played=('game_id', 'nunique')
    )
    .reset_index()
)

target_data['target_fantasy_ppg'] = (
    target_data['total_ppr']
    / target_data['games_played'].replace(0, np.nan)
)

target_data = target_data.rename(
    columns={'season': 'prediction_season'}
)

# Merge target variable into model dataset
model_data = model_data.drop(
    columns=['target_fantasy_ppg'],
    errors='ignore'
).merge(
    target_data[
        ['player_id', 'prediction_season', 'target_fantasy_ppg']
    ],
    on=['player_id', 'prediction_season'],
    how='left',
    validate='one_to_one'
)

# Validate results
print("Dataset shape:", model_data.shape)
print("Available targets:", 
      model_data['target_fantasy_ppg'].notna().sum())
print("Missing targets:", 
      model_data['target_fantasy_ppg'].isna().sum())

model_data.groupby('prediction_season')['target_fantasy_ppg'].agg(
    ['size', 'count', 'mean', 'min', 'max']
)

# %%
# Identify historical observations without targets
missing_targets = model_data[
    (model_data['prediction_season'] < 2026) &
    (model_data['target_fantasy_ppg'].isna())
].copy()

print("Missing historical targets:", len(missing_targets))

print("\nAverage previous-season PPG without a target:")
print(missing_targets['fantasy_ppg_lag1'].mean())

print("\nAverage previous-season PPG with a target:")
print(model_data.loc[
    model_data['target_fantasy_ppg'].notna(),
    'fantasy_ppg_lag1'
].mean())

print("\nMissing targets by prediction season:")
print(missing_targets.groupby('prediction_season').size())

# Examine the most productive receivers with missing targets
missing_targets[
    [
        'player_display_name',
        'prediction_season',
        'age',
        'years_exp',
        'games_played_lag1',
        'fantasy_ppg_lag1'
    ]
].sort_values('fantasy_ppg_lag1', ascending=False).head(20)

# %%
# Retain historical observations with valid targets
labeled_data = model_data[
    (model_data['prediction_season'] < 2026) &
    (model_data['target_fantasy_ppg'].notna())
].copy()

# Chronological splits
train_data = labeled_data[
    labeled_data['prediction_season'] <= 2023
].copy()

val_data = labeled_data[
    labeled_data['prediction_season'] == 2024
].copy()

test_data = labeled_data[
    labeled_data['prediction_season'] == 2025
].copy()

prediction_data = model_data[
    model_data['prediction_season'] == 2026
].copy()

# Exclude identifiers and target from predictors
exclude_model_columns = [
    'player_id',
    'player_name',
    'player_display_name',
    'prediction_season',
    'target_fantasy_ppg'
]

feature_columns = [
    col for col in model_data.columns
    if col not in exclude_model_columns
]

# Construct training datasets
X_train = train_data[feature_columns]
y_train = train_data['target_fantasy_ppg']

# Construct validation datasets
X_val = val_data[feature_columns]
y_val = val_data['target_fantasy_ppg']

# Construct testing datasets
X_test = test_data[feature_columns]
y_test = test_data['target_fantasy_ppg']

# Construct 2026 prediction dataset
X_2026 = prediction_data[feature_columns]

# Validate splits
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
print("2026 predictions:", X_2026.shape)

print("\nNon-numeric predictors:",
      X_train.select_dtypes(exclude='number').columns.tolist())

print("Missing training targets:", y_train.isna().sum())
print("Missing validation targets:", y_val.isna().sum())
print("Missing testing targets:", y_test.isna().sum())

# %% [markdown]
# Finalized roster and receiving-competition features

# %%
# Load historical weekly rosters
weekly_rosters = nfl.load_rosters_weekly(
    list(range(2017, 2027))
).to_pandas()

# Keep opening-week roster records
week1_rosters = weekly_rosters[
    (weekly_rosters['game_type'] == 'REG') &
    (weekly_rosters['week'] == 1)
].copy()

# Keep players associated with team rosters
opening_rosters = week1_rosters[
    week1_rosters['status'].isin(['ACT', 'INA', 'RES'])
].copy()

# Check roster coverage
print("Teams represented by season:")
print(opening_rosters.groupby('season')['team'].nunique())

print("\nWide receivers by season:")
print(
    opening_rosters[opening_rosters['position'] == 'WR']
    .groupby('season')['gsis_id'].nunique()
)

# Check conflicting team assignments
team_counts = (
    opening_rosters
    .groupby(['season', 'gsis_id'])['team']
    .nunique()
)

print("\nConflicting team assignments:",
      (team_counts > 1).sum())

print("\nMissing player IDs:",
      opening_rosters['gsis_id'].isna().sum())

# %%
# Identify missing teams in 2017
all_teams_2017 = set(
    weekly_rosters.loc[
        (weekly_rosters['season'] == 2017) &
        (weekly_rosters['game_type'] == 'REG'),
        'team'
    ].dropna()
)

opening_teams_2017 = set(
    opening_rosters.loc[
        opening_rosters['season'] == 2017, 'team'
    ]
)

print("Missing 2017 teams:",
      all_teams_2017 - opening_teams_2017)

# Create unique opening-season player-team assignments
opening_teams = opening_rosters[
    ['season', 'gsis_id', 'team']
].drop_duplicates().rename(columns={
    'season': 'prediction_season',
    'gsis_id': 'player_id',
    'team': 'opening_team'
})

# Check coverage without modifying model_data
roster_coverage = model_data[
    ['player_id', 'player_display_name', 'prediction_season']
].merge(
    opening_teams,
    on=['player_id', 'prediction_season'],
    how='left',
    validate='one_to_one'
)

roster_coverage['has_roster'] = (
    roster_coverage['opening_team'].notna()
)

print("\nRoster coverage by prediction season:")

display(
    roster_coverage.groupby('prediction_season')['has_roster']
    .agg(['size', 'sum', 'mean'])
)

print("\nTotal missing roster assignments:",
      roster_coverage['opening_team'].isna().sum())

# %%
# Compare roster coverage against target availability
roster_audit = roster_coverage.merge(
    model_data[
        [
            'player_id',
            'prediction_season',
            'target_fantasy_ppg',
            'fantasy_ppg_lag1'
        ]
    ],
    on=['player_id', 'prediction_season'],
    how='left',
    validate='one_to_one'
)

roster_audit['has_target'] = (
    roster_audit['target_fantasy_ppg'].notna()
)

# Examine coverage among labeled historical observations
labeled_roster_audit = roster_audit[
    roster_audit['has_target']
]

print("Roster coverage among labeled observations:")
print(labeled_roster_audit['has_roster'].mean() * 100)

display(
    labeled_roster_audit.groupby('prediction_season')['has_roster']
    .agg(['size', 'sum', 'mean'])
)

# Examine fantasy-relevant receivers with missing roster data
display(
    labeled_roster_audit[
        ~labeled_roster_audit['has_roster']
    ][
        [
            'player_display_name',
            'prediction_season',
            'fantasy_ppg_lag1',
            'target_fantasy_ppg'
        ]
    ].sort_values(
        'fantasy_ppg_lag1', ascending=False
    ).head(20)
)

# %%
# Identify labeled receivers missing opening roster assignments
missing_roster = labeled_roster_audit[
    ~labeled_roster_audit['has_roster']
].copy()

# Check against unfiltered Week 1 rosters
missing_roster_check = missing_roster.merge(
    week1_rosters[
        ['gsis_id', 'season', 'team', 'status']
    ].drop_duplicates(),
    left_on=['player_id', 'prediction_season'],
    right_on=['gsis_id', 'season'],
    how='left'
)

print("Roster statuses among missing receivers:")
print(missing_roster_check['status'].value_counts(dropna=False))

# Inspect the most productive missing receivers
missing_roster_check[
    [
        'player_display_name',
        'prediction_season',
        'fantasy_ppg_lag1',
        'target_fantasy_ppg',
        'team',
        'status'
    ]
].sort_values(
    'fantasy_ppg_lag1', ascending=False
).head(20)

# %%
# Add Week 2 records for Miami and Tampa Bay in 2017
delayed_openers = weekly_rosters[
    (weekly_rosters['season'] == 2017) &
    (weekly_rosters['week'] == 2) &
    (weekly_rosters['game_type'] == 'REG') &
    (weekly_rosters['team'].isin(['MIA', 'TB']))
]

expanded_rosters = pd.concat(
    [week1_rosters, delayed_openers],
    ignore_index=True
)

# Include players still associated with their teams
valid_statuses = ['ACT', 'INA', 'RES', 'DEV', 'SUS', 'PUP']

expanded_rosters = expanded_rosters[
    expanded_rosters['status'].isin(valid_statuses)
].dropna(subset=['gsis_id']).copy()

# Check for conflicting team assignments
team_counts = (
    expanded_rosters
    .groupby(['season', 'gsis_id'])['team']
    .nunique()
)

print("Conflicting team assignments:",
      (team_counts > 1).sum())

print("\nTeams represented by season:")
print(expanded_rosters.groupby('season')['team'].nunique())

# Measure updated coverage
expanded_keys = expanded_rosters[
    ['season', 'gsis_id']
].drop_duplicates().rename(columns={
    'season': 'prediction_season',
    'gsis_id': 'player_id'
})

expanded_keys['has_expanded_roster'] = True

expanded_coverage = labeled_roster_audit.merge(
    expanded_keys,
    on=['player_id', 'prediction_season'],
    how='left',
    validate='one_to_one'
)

print("\nUpdated labeled roster coverage:")
print(
    expanded_coverage['has_expanded_roster']
    .notna().mean() * 100
)

# %%
# Aggregate historical receiving production across all positions
historical_receiving = (
    player_stats_all[
        player_stats_all['season_type'] == 'REG'
    ]
    .groupby(['player_id', 'season', 'team'], as_index=False)
    .agg(
        targets=('targets', 'sum'),
        receptions=('receptions', 'sum'),
        receiving_yards=('receiving_yards', 'sum'),
        receiving_tds=('receiving_tds', 'sum')
    )
)

# Align historical production with the upcoming season
historical_receiving['prediction_season'] = (
    historical_receiving['season'] + 1
)

print("Dataset shape:", historical_receiving.shape)

print("\nMissing values:")
print(historical_receiving.isna().sum())

display(
    historical_receiving[
        (historical_receiving['team'] == 'BUF') &
        (historical_receiving['season'] == 2023)
    ].sort_values('targets', ascending=False).head(15)
)

# %%
# Compare historical and opening-season team abbreviations
for season in sorted(expanded_rosters['season'].unique()):

    historical_teams = set(
        historical_receiving.loc[
            historical_receiving['prediction_season'] == season,
            'team'
        ]
    )

    current_teams = set(
        expanded_rosters.loc[
            expanded_rosters['season'] == season,
            'team'
        ]
    )

    print(f"\nPrediction season: {season}")
    print("Historical only:", historical_teams - current_teams)
    print("Opening roster only:", current_teams - historical_teams)

# %%
# Standardize franchise abbreviations
expanded_rosters['team'] = expanded_rosters['team'].replace({
    'OAK': 'LV'
})

# Verify team consistency after standardization
for season in sorted(expanded_rosters['season'].unique()):

    historical_teams = set(
        historical_receiving.loc[
            historical_receiving['prediction_season'] == season,
            'team'
        ]
    )

    current_teams = set(
        expanded_rosters.loc[
            expanded_rosters['season'] == season,
            'team'
        ]
    )

    assert historical_teams == current_teams, (
        f"Team mismatch in {season}"
    )

print("All team abbreviations are consistent.")

# %%
# Create opening-season team assignments
current_assignments = expanded_rosters[
    ['season', 'gsis_id', 'team']
].drop_duplicates().rename(columns={
    'season': 'prediction_season',
    'gsis_id': 'player_id',
    'team': 'current_team'
})

# Match historical players to their upcoming teams
target_movement = historical_receiving.merge(
    current_assignments,
    on=['player_id', 'prediction_season'],
    how='left',
    validate='many_to_one'
)

# Identify targets earned by players who did not return
target_movement['departed'] = (
    target_movement['team'] != target_movement['current_team']
)

target_movement['vacated_targets'] = (
    target_movement['targets'] * target_movement['departed']
)

# Aggregate at the team-season level
team_vacated_targets = (
    target_movement
    .groupby(['team', 'prediction_season'], as_index=False)
    .agg(
        previous_team_targets=('targets', 'sum'),
        vacated_targets=('vacated_targets', 'sum')
    )
)

team_vacated_targets['vacated_target_share'] = (
    team_vacated_targets['vacated_targets'] /
    team_vacated_targets['previous_team_targets']
)

print("Dataset shape:", team_vacated_targets.shape)

# Inspect Buffalo entering 2024
display(
    team_vacated_targets[
        (team_vacated_targets['team'] == 'BUF') &
        (team_vacated_targets['prediction_season'] == 2024)
    ]
)

# Inspect teams with the most vacated targets
display(
    team_vacated_targets.sort_values(
        'vacated_targets', ascending=False
    ).head(10)
)

# %%
# Validate vacated target calculations
assert len(team_vacated_targets) == 320

assert team_vacated_targets['vacated_target_share'].between(0, 1).all()

assert (
    team_vacated_targets['vacated_targets'] <=
    team_vacated_targets['previous_team_targets']
).all()

print("All validation checks passed.")

# Create player name lookup
player_names = player_stats_all[
    ['player_id', 'player_display_name']
].drop_duplicates('player_id')

# Inspect Buffalo's departing players entering 2024
buffalo_departures = target_movement[
    (target_movement['team'] == 'BUF') &
    (target_movement['prediction_season'] == 2024) &
    (target_movement['departed']) &
    (target_movement['targets'] > 0)
].merge(
    player_names,
    on='player_id',
    how='left',
    validate='many_to_one'
)

display(
    buffalo_departures[
        ['player_display_name', 'targets', 'current_team']
    ].sort_values('targets', ascending=False)
)

print("\nVacated targets distribution:")
print(team_vacated_targets['vacated_targets'].describe())

print("\nVacated target share distribution:")
print(team_vacated_targets['vacated_target_share'].describe())

# %%
# Identify players who recorded stats for their current team
# during the previous season
target_movement['returning_player'] = (
    (~target_movement['departed'])
    .groupby([
        target_movement['player_id'],
        target_movement['prediction_season']
    ])
    .transform('any')
)

# Identify incoming players with historical production
incoming_players = target_movement[
    (target_movement['current_team'].notna()) &
    (~target_movement['returning_player'])
].copy()

# Aggregate incoming target competition by destination team
team_incoming_targets = (
    incoming_players
    .groupby(['current_team', 'prediction_season'], as_index=False)
    .agg(incoming_targets=('targets', 'sum'))
    .rename(columns={'current_team': 'team'})
)

# Inspect Buffalo's incoming players entering 2024
buffalo_arrivals = incoming_players[
    (incoming_players['current_team'] == 'BUF') &
    (incoming_players['prediction_season'] == 2024) &
    (incoming_players['targets'] > 0)
].merge(
    player_names,
    on='player_id',
    how='left',
    validate='many_to_one'
)

display(
    buffalo_arrivals[
        ['player_display_name', 'team', 'targets', 'current_team']
    ].sort_values('targets', ascending=False)
)

display(
    team_incoming_targets[
        (team_incoming_targets['team'] == 'BUF') &
        (team_incoming_targets['prediction_season'] == 2024)
    ]
)

# %%
# Combine outgoing and incoming target production
team_target_competition = team_vacated_targets.merge(
    team_incoming_targets,
    on=['team', 'prediction_season'],
    how='left',
    validate='one_to_one'
)

# Teams without incoming historical production have zero incoming targets
team_target_competition['incoming_targets'] = (
    team_target_competition['incoming_targets'].fillna(0)
)

# Calculate net vacated targets
team_target_competition['net_vacated_targets'] = (
    team_target_competition['vacated_targets'] -
    team_target_competition['incoming_targets']
)

# Normalize relative to previous offensive volume
team_target_competition['net_vacated_target_share'] = (
    team_target_competition['net_vacated_targets'] /
    team_target_competition['previous_team_targets']
)

print("Dataset shape:", team_target_competition.shape)

# Inspect Buffalo entering 2024
display(
    team_target_competition[
        (team_target_competition['team'] == 'BUF') &
        (team_target_competition['prediction_season'] == 2024)
    ]
)

# Inspect teams with the largest increase in available opportunity
display(
    team_target_competition.sort_values(
        'net_vacated_targets', ascending=False
    ).head(10)
)

# Inspect teams with the largest increase in competition
display(
    team_target_competition.sort_values(
        'net_vacated_targets', ascending=True
    ).head(10)
)

# %%
# Aggregate previous-season targets and games played
previous_player_receiving = (
    player_stats_all[
        player_stats_all['season_type'] == 'REG'
    ]
    .groupby(['player_id', 'season'], as_index=False)
    .agg(
        previous_targets=('targets', 'sum'),
        previous_games_played=('game_id', 'nunique')
    )
)

# Calculate targets per game
previous_player_receiving['previous_targets_per_game'] = (
    previous_player_receiving['previous_targets'] /
    previous_player_receiving['previous_games_played']
)

# Align with upcoming prediction season
previous_player_receiving['prediction_season'] = (
    previous_player_receiving['season'] + 1
)

previous_player_receiving = previous_player_receiving.drop(
    columns=['season']
)

# Create opening-season receiver profiles
receiver_profiles = expanded_rosters[
    expanded_rosters['position'].isin(['WR', 'TE', 'RB', 'FB'])
][
    [
        'gsis_id', 'season', 'team', 'full_name',
        'position', 'status', 'years_exp',
        'rookie_year', 'draft_number'
    ]
].copy()

receiver_profiles = receiver_profiles.rename(columns={
    'gsis_id': 'player_id',
    'season': 'prediction_season'
}).drop_duplicates()

# Attach previous-season production
receiver_profiles = receiver_profiles.merge(
    previous_player_receiving,
    on=['player_id', 'prediction_season'],
    how='left',
    validate='many_to_one'
)

# Identify rookies
receiver_profiles['is_rookie'] = (
    receiver_profiles['rookie_year'] ==
    receiver_profiles['prediction_season']
).astype(int)

# Validate dataset
print("Dataset shape:", receiver_profiles.shape)

print("\nDuplicate player-seasons:",
      receiver_profiles.duplicated(
          ['player_id', 'prediction_season']
      ).sum())

print("\nMissing values:")
print(receiver_profiles.isna().sum())

# Inspect Buffalo entering 2024
display(
    receiver_profiles[
        (receiver_profiles['team'] == 'BUF') &
        (receiver_profiles['prediction_season'] == 2024)
    ][
        [
            'full_name', 'position', 'status',
            'previous_targets', 'previous_games_played',
            'previous_targets_per_game',
            'is_rookie', 'draft_number'
        ]
    ].sort_values('previous_targets_per_game', ascending=False)
)

# %%
# Select wide receivers
wr_profiles = receiver_profiles[
    receiver_profiles['position'] == 'WR'
].copy()

# Identify relevant WR competition
wr_competitors = wr_profiles[
    wr_profiles['status'] != 'DEV'
].copy()

# Compare each WR against his upcoming teammates
wr_comparisons = wr_profiles.merge(
    wr_competitors,
    on=['team', 'prediction_season'],
    how='left',
    suffixes=('', '_competitor')
)

# Count teammates with greater historical target volume
wr_comparisons['more_targets'] = (
    (wr_comparisons['player_id'] !=
     wr_comparisons['player_id_competitor']) &
    (wr_comparisons['previous_targets_competitor'] >
     wr_comparisons['previous_targets'])
)

# Count teammates with greater targets per game
wr_comparisons['more_targets_per_game'] = (
    (wr_comparisons['player_id'] !=
     wr_comparisons['player_id_competitor']) &
    (wr_comparisons['previous_targets_per_game_competitor'] >
     wr_comparisons['previous_targets_per_game'])
)

# Calculate historical rankings
wr_rankings = (
    wr_comparisons
    .groupby(['player_id', 'prediction_season'], as_index=False)
    .agg(
        historical_wr_target_rank=('more_targets', 'sum'),
        historical_wr_tpg_rank=('more_targets_per_game', 'sum')
    )
)

# Convert counts into rankings (zero competitors ahead = rank 1)
wr_rankings['historical_wr_target_rank'] += 1
wr_rankings['historical_wr_tpg_rank'] += 1

# Attach rankings to receiver profiles
wr_profiles = wr_profiles.merge(
    wr_rankings,
    on=['player_id', 'prediction_season'],
    how='left',
    validate='one_to_one'
)

# Players without historical production cannot be ranked
wr_profiles.loc[
    wr_profiles['previous_targets'].isna(),
    'historical_wr_target_rank'
] = float('nan')

wr_profiles.loc[
    wr_profiles['previous_targets_per_game'].isna(),
    'historical_wr_tpg_rank'
] = float('nan')

# Inspect Buffalo entering 2024
display(
    wr_profiles[
        (wr_profiles['team'] == 'BUF') &
        (wr_profiles['prediction_season'] == 2024)
    ][
        [
            'full_name', 'status',
            'previous_targets',
            'previous_targets_per_game',
            'historical_wr_target_rank',
            'historical_wr_tpg_rank'
        ]
    ].sort_values('historical_wr_target_rank')
)

# %%
# Exclude practice squad players from competition
receiving_competitors = receiver_profiles[
    receiver_profiles['status'] != 'DEV'
].copy()

# Compare each WR against his upcoming teammates
teammate_comparisons = wr_profiles[
    ['player_id', 'prediction_season', 'team']
].merge(
    receiving_competitors[
        [
            'player_id', 'prediction_season', 'team',
            'position', 'previous_targets',
            'previous_targets_per_game'
        ]
    ],
    on=['team', 'prediction_season'],
    how='left',
    suffixes=('', '_teammate')
)

# Exclude the receiver himself
is_teammate = (
    teammate_comparisons['player_id'] !=
    teammate_comparisons['player_id_teammate']
)

# Separate competition by position
for position, feature in [
    (['WR'], 'other_wr_targets'),
    (['TE'], 'other_te_targets'),
    (['RB', 'FB'], 'other_rb_targets')
]:
    teammate_comparisons[feature] = (
        teammate_comparisons['previous_targets']
        .where(
            is_teammate &
            teammate_comparisons['position'].isin(position),
            0
        ).fillna(0)
    )

# Identify individual WR competition
teammate_comparisons['competing_wr_tpg'] = (
    teammate_comparisons['previous_targets_per_game']
    .where(
        is_teammate &
        (teammate_comparisons['position'] == 'WR')
    )
)

# Aggregate player-specific competition
individual_competition = (
    teammate_comparisons
    .groupby(['player_id', 'prediction_season'], as_index=False)
    .agg(
        other_wr_targets=('other_wr_targets', 'sum'),
        other_te_targets=('other_te_targets', 'sum'),
        other_rb_targets=('other_rb_targets', 'sum'),
        top_competing_wr_tpg=('competing_wr_tpg', 'max')
    )
)

# Inspect Buffalo entering 2024
display(
    wr_profiles[
        (wr_profiles['team'] == 'BUF') &
        (wr_profiles['prediction_season'] == 2024)
    ][['player_id', 'prediction_season', 'full_name', 'status']]
    .merge(
        individual_competition,
        on=['player_id', 'prediction_season'],
        validate='one_to_one'
    )
)

# %%
# Retrieve each receiver's previous-season team
previous_teams = season_data[
    ['player_id', 'season', 'team']
].copy()

previous_teams['prediction_season'] = previous_teams['season'] + 1

previous_teams = previous_teams.drop(
    columns=['season']
).rename(columns={'team': 'previous_team'})

# Match upcoming team and roster status
roster_features = wr_profiles[
    ['player_id', 'prediction_season', 'team', 'status']
].merge(
    previous_teams,
    on=['player_id', 'prediction_season'],
    how='left',
    validate='one_to_one'
)

# Identify offseason team changes
roster_features['team_changed'] = (
    roster_features['team'] != roster_features['previous_team']
).astype(float)

# Preserve missing values when previous team is unknown
roster_features.loc[
    roster_features['previous_team'].isna(),
    'team_changed'
] = float('nan')

# Inspect team changes
display(roster_features['team_changed'].value_counts(dropna=False))

# Inspect roster status distribution
display(roster_features['status'].value_counts())

# Inspect example players
display(
    roster_features[
        (roster_features['prediction_season'] == 2024) &
        (roster_features['team'] == 'BUF')
    ]
)

# %%
# Encode opening-season roster status
roster_features['roster_active'] = (
    roster_features['status'] == 'ACT'
).astype(int)

roster_features['roster_practice_squad'] = (
    roster_features['status'] == 'DEV'
).astype(int)

roster_features['roster_unavailable'] = (
    roster_features['status'].isin(['RES', 'INA', 'SUS', 'PUP'])
).astype(int)

status_columns = [
    'roster_active',
    'roster_practice_squad',
    'roster_unavailable'
]

# Validate that every player belongs to exactly one category
assert roster_features[status_columns].sum(axis=1).eq(1).all()

print("Roster status encoding validated.")

display(roster_features[status_columns].sum())

# %%
# Combine individual roster features
combined_roster_features = roster_features[
    [
        'player_id',
        'prediction_season',
        'team',
        'team_changed',
        'roster_active',
        'roster_practice_squad',
        'roster_unavailable'
    ]
].merge(
    wr_rankings,
    on=['player_id', 'prediction_season'],
    how='left',
    validate='one_to_one'
)

# Preserve missing historical rankings
rank_columns = [
    'historical_wr_target_rank',
    'historical_wr_tpg_rank'
]

combined_roster_features = combined_roster_features.drop(
    columns=rank_columns
).merge(
    wr_profiles[
        ['player_id', 'prediction_season'] + rank_columns
    ],
    on=['player_id', 'prediction_season'],
    how='left',
    validate='one_to_one'
)

# Merge individual teammate competition
combined_roster_features = combined_roster_features.merge(
    individual_competition,
    on=['player_id', 'prediction_season'],
    how='left',
    validate='one_to_one'
)

# Merge upcoming team's target competition
combined_roster_features = combined_roster_features.merge(
    team_target_competition,
    on=['team', 'prediction_season'],
    how='left',
    validate='many_to_one'
)

# Remove nonnumeric team identifier
combined_roster_features = combined_roster_features.drop(
    columns=['team']
)

# Merge with original model dataset
model_data_roster = model_data.merge(
    combined_roster_features,
    on=['player_id', 'prediction_season'],
    how='left',
    validate='one_to_one'
)

# Identify newly added features
new_roster_columns = [
    col for col in model_data_roster.columns
    if col not in model_data.columns
]

# Validate
assert len(model_data_roster) == len(model_data)

print("Original dataset shape:", model_data.shape)
print("Enhanced dataset shape:", model_data_roster.shape)
print("New features:", len(new_roster_columns))

print("\nMissing percentage by new feature:")
display(
    (model_data_roster[new_roster_columns].isna().mean() * 100)
    .round(2)
)

# %%
# Define enhanced feature columns
feature_columns_roster = feature_columns + new_roster_columns

# Keep labeled historical observations
labeled_data_roster = model_data_roster[
    (model_data_roster['prediction_season'] < 2026) &
    (model_data_roster['target_fantasy_ppg'].notna())
].copy()

# Create temporal splits
train_data_roster = labeled_data_roster[
    labeled_data_roster['prediction_season'] <= 2023
]

val_data_roster = labeled_data_roster[
    labeled_data_roster['prediction_season'] == 2024
]

test_data_roster = labeled_data_roster[
    labeled_data_roster['prediction_season'] == 2025
]

prediction_data_roster = model_data_roster[
    model_data_roster['prediction_season'] == 2026
]

# Prepare model inputs and targets
X_train_roster = train_data_roster[feature_columns_roster]
y_train_roster = train_data_roster['target_fantasy_ppg']

X_val_roster = val_data_roster[feature_columns_roster]
y_val_roster = val_data_roster['target_fantasy_ppg']

X_test_roster = test_data_roster[feature_columns_roster]
y_test_roster = test_data_roster['target_fantasy_ppg']

X_2026_roster = prediction_data_roster[feature_columns_roster]

# Confirm identical observations and ordering
for original, enhanced in [
    (train_data, train_data_roster),
    (val_data, val_data_roster),
    (test_data, test_data_roster)
]:
    pd.testing.assert_frame_equal(
        original.reset_index(drop=True),
        enhanced[original.columns].reset_index(drop=True)
    )

print("All split validation checks passed.")
print("Training:", X_train_roster.shape)
print("Validation:", X_val_roster.shape)
print("Testing:", X_test_roster.shape)
print("2026 Predictions:", X_2026_roster.shape)

# %%
expected_shapes = {
    'X_train_roster': (1142, 192),
    'y_train_roster': (1142,),
    'X_val_roster': (170, 192),
    'y_val_roster': (170,),
    'X_test_roster': (170, 192),
    'y_test_roster': (170,),
    'X_2026_roster': (226, 192),
}
for name, expected_shape in expected_shapes.items():
    actual_shape = globals()[name].shape
    if actual_shape != expected_shape:
        raise ValueError(f"{name} has shape {actual_shape}; expected {expected_shape}.")
if model_data_roster.shape != (2207, 197):
    raise ValueError("model_data_roster must be (2207, 197).")
if len(new_roster_columns) != 16:
    raise ValueError("Expected exactly 16 finalized roster features.")
print("Validated finalized roster dataset and temporal split dimensions.")

# %% [markdown]
# Modeling

# %%
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

from xgboost import XGBRegressor
from tabpfn import TabPFNRegressor

from time import perf_counter

# Baseline: predict previous season's fantasy PPG
baseline_val_predictions = X_val_roster['fantasy_ppg_lag1']

baseline_mae = mean_absolute_error(
    y_val_roster, baseline_val_predictions
)

baseline_rmse = np.sqrt(mean_squared_error(
    y_val_roster, baseline_val_predictions
))

baseline_r2 = r2_score(
    y_val_roster, baseline_val_predictions
)

print("Baseline Validation Results (2024)")
print(f"MAE:  {baseline_mae:.4f}")
print(f"RMSE: {baseline_rmse:.4f}")
print(f"R²:   {baseline_r2:.4f}")

# %%
# Initialize XGBoost model
xgb_model_roster = XGBRegressor(
    objective='reg:squarederror',
    n_estimators=300,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

# Train model
start_time = perf_counter()

xgb_model_roster.fit(X_train_roster, y_train_roster)

xgb_training_time = perf_counter() - start_time

# Generate validation predictions
xgb_roster_val_predictions = xgb_model_roster.predict(
    X_val_roster
)

print("XGBoost Validation Results (2024)")
print(f"MAE:  {mean_absolute_error(y_val_roster, xgb_roster_val_predictions):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_val_roster, xgb_roster_val_predictions)):.4f}")
print(f"R²:   {r2_score(y_val_roster, xgb_roster_val_predictions):.4f}")
print(f"Training time: {xgb_training_time:.2f} seconds")

# %%
import os
from getpass import getpass

if not os.environ.get("TABPFN_TOKEN"):
    os.environ["TABPFN_TOKEN"] = getpass("Enter TabPFN token: ")

# %%
# Initialize TabPFN model
tabpfn_model_roster = TabPFNRegressor()

# Train model
start_time = perf_counter()

tabpfn_model_roster.fit(X_train_roster, y_train_roster)

tabpfn_training_time = perf_counter() - start_time

# Generate validation predictions
tabpfn_roster_val_predictions = tabpfn_model_roster.predict(
    X_val_roster
)

print("TabPFN Validation Results (2024)")
print(f"MAE:  {mean_absolute_error(y_val_roster, tabpfn_roster_val_predictions):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_val_roster, tabpfn_roster_val_predictions)):.4f}")
print(f"R²:   {r2_score(y_val_roster, tabpfn_roster_val_predictions):.4f}")
print(f"Training time: {tabpfn_training_time:.2f} seconds")

# %%
# Compare validation performance
untuned_results = []

for name, predictions in [
    ('Previous Season Baseline', baseline_val_predictions),
    ('XGBoost', xgb_roster_val_predictions),
    ('TabPFN', tabpfn_roster_val_predictions)
]:
    untuned_results.append({
        'Model': name,
        'MAE': mean_absolute_error(y_val_roster, predictions),
        'RMSE': np.sqrt(mean_squared_error(y_val_roster, predictions)),
        'R2': r2_score(y_val_roster, predictions)
    })

untuned_results = pd.DataFrame(untuned_results)

display(untuned_results.round(4))
