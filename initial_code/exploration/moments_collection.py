#%%
import pandas as pd
from plotnine import *
import numpy as np

#%%
# Preliminaries 
MIN_SEASON = 2006
MAX_SEASON = 2018
season_list = [f"{i}-{str(i + 1)[-2:]}" for i in range(MIN_SEASON, MAX_SEASON + 1)]

df = pd.read_csv("../data/processed/nba_team_historical_percentiles.csv")
df = df[df["Season"].isin(season_list)]

team_mapping = {
    "Charlotte Bobcats": "Charlotte Hornets",
    "New Jersey Nets": "Brooklyn Nets",
    "New Orleans Hornets": "New Orleans Pelicans",
    "Los Angeles Clippers" : "LA Clippers",
    "Seattle SuperSonics" : "Oklahoma City Thunder",
    "New Orleans/Oklahoma City Hornets" : "New Orleans Pelicans"
}

df["Team"] = df["Team"].replace(team_mapping)

#%%
from scipy.stats import spearmanr
df_hist = pd.pivot_table(df, values = "WinPCT", index = "Team", columns = "Season")

df_hist

seasons = sorted(df_hist.columns)

results = []
for lag in range(1, 4):
    for i in range(len(seasons) - lag):
        season_1 = seasons[i]
        season_2 = seasons[i + lag]

        print(season_1, season_2)

        paired = df_hist[[season_1, season_2]]

        # print(paired)

        rho, p_value = spearmanr(
            paired[season_1],
            paired[season_2]
        )

        results.append({
            "Lag": lag,
            "Season_1": season_1,
            "Season_2": season_2,
            "N_Teams": len(paired),
            "Spearman_Rho": rho,
            "P_Value": p_value
        })

corr_df = pd.DataFrame(results)

display(corr_df)

summary = (
    corr_df
    .groupby("Lag")
    .agg(
        Mean_Rho=("Spearman_Rho", "mean"),
        Median_Rho=("Spearman_Rho", "median"),
        SD_Rho=("Spearman_Rho", "std"),
        N_Comparisons=("Spearman_Rho", "count")
    )
    .reset_index()
)

display(summary)

(
    ggplot(corr_df, aes(x="Season_1", y="Spearman_Rho",
                        color="factor(Lag)", group="Lag"))
    + geom_point()
    + geom_line()
    + labs(
        title="NBA Team Win Percentage Rank Correlations",
        x="Starting Season",
        y="Spearman Rank Correlation",
        color="Seasons Apart"
    )
    + geom_hline(yintercept = 0)
    + theme_bw()
    + theme(axis_text_x=element_text(rotation=45, ha="right"))
)

#%%
# Covariance matrix (normal, gotten from the data)

rho_by_start = (
    corr_df
    .pivot(index="Season_1", columns="Lag", values="Spearman_Rho")
    .rename(columns={
        1: "Lag_1",
        2: "Lag_2",
        3: "Lag_3",
        4: "Lag_4"
    })
)

# rho_by_start

# # Use only starting seasons with all three correlations
rho_complete = rho_by_start.dropna()

# # Empirical covariance matrix
cov_rho = rho_complete.cov()

print(cov_rho)

#%%
from sklearn.covariance import LedoitWolf