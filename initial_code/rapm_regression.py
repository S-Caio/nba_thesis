#%%
import pandas as pd
import numpy as np
from plotnine import *
from nba_api.stats.endpoints import leaguedashplayerbiostats

#%%
from unidecode import unidecode
import re

substitutions = {
    "t.j. leaf" : "tj leaf", 
    "nigel hayes-davis" : "nigel hayes",
    "walt lemon" : "walter lemon",
    "enes freedom" : "enes kanter"
}

suffixes = ["Jr.", "Jr", "I", "II", "III", "IV", "jr.", "jr", "i", "ii", "iii", "iv"]

pattern = r"\s+(?:" + "|".join(
    re.escape(s) for s in sorted(suffixes, key=len, reverse=True)
) + r")$"

def normalise_text(s, pattern = pattern, substitutions = substitutions):
    s = unidecode(s)
    s = s.lower().strip()
    s = re.sub(pattern, "", s)

    s = substitutions.get(s, s)
    return s
#%%
seasons_list = [f"{i}-{str(i+1)[2:]}" for i in range(2006, 2018)]

df_list = []
for season in seasons_list:
    # Read RAPM data
    season_table = pd.read_csv(f"rapm_data/darko-wowy-rapm-{season}-season.csv")
    season_table["season"] = season
    season_table["Player"] = [normalise_text(name) for name in season_table["Player"]]

    # Read player bio data
    player_bio = leaguedashplayerbiostats.LeagueDashPlayerBioStats(season=season).get_data_frames()[0]
    player_bio = player_bio[["PLAYER_NAME", "AGE"]]
    player_bio["PLAYER_NAME"] = [normalise_text(name) for name in player_bio["PLAYER_NAME"]]

    merge_check = season_table.merge(player_bio, how = "outer", left_on="Player", right_on="PLAYER_NAME")
    print(season)
    display(merge_check[merge_check["Player"].isna()])

    merged_table = season_table.merge(player_bio, how = "inner", left_on="Player", right_on="PLAYER_NAME")
    df_list.append(merged_table)

df = pd.concat(df_list)
df

#%%
(
    ggplot(df, aes(x = "WOWY RAPM", fill = "season"))
    + geom_histogram()
    + facet_wrap("season")
)

#%%
lag_tables = []

for season_id, season in enumerate(seasons_list):
    if season_id == len(seasons_list) - 1:
        break

    next_season_id = season_id + 1
    next_season = seasons_list[next_season_id]

    # season_df = df.groupby(["season",, "Player"])[["WOWY_RAPM", "AGE"]].mean()

    season_df = df[df["season"] == season]
    next_season_df = df[df["season"] == next_season][["Player", "AGE", "WOWY RAPM"]]
    next_season_df.columns = ["Player", "age_next_season", "rapm_next"]

    time_df = season_df.merge(next_season_df, on = "Player")
    display(time_df)


    data = pd.DataFrame({
        "season" : season,
        "season_afterwards" : next_season,
        "player" : time_df["Player"],
        "rapm_lag" : time_df["WOWY RAPM"],
        "age_next" : time_df["age_next_season"],
        "rapm_next" : time_df["rapm_next"]
    })

    lag_tables.append(data)

lag_df = pd.concat(lag_tables)
lag_df["age_next"] = lag_df["age_next"].astype(str)

#%%
print(lag_df.index.is_unique, len(lag_df))   # I expect False

df_dropped = (lag_df
      .dropna(subset=["rapm_next", "rapm_lag", "age_next", "player", "season_afterwards"])
      .reset_index(drop=True))               # key step

# md = smf.mixedlm(
#     "rapm_next ~ rapm_lag + age_next + C(age_next)",
#     data=df_dropped,
#     groups=np.ones(len(df)),
#     re_formula="0",
#     vc_formula={"player": "0 + C(player)", "season": "0 + C(season_afterwards)"},
# )

# mdf = md.fit()
# print(mdf.summary())
#%%
import statsmodels.formula.api as smf 
# md = smf.mixedlm("rapm_next ~ rapm_lag + C(age_next)", data = lag_df, groups = "player")
md = smf.mixedlm("rapm_next ~ rapm_lag", data = lag_df, groups = "age_next")
# md = smf.ols("rapm_next ~ rapm_lag + C(age_next)", data = lag_df)


# md = smf.mixedlm(
#     "rapm_next ~ rapm_lag + age_next + C(age_next)",
#     data=df,
#     groups=np.ones(len(df)),
#     vc_formula={"player": "0 + C(player)", "season": "0 + C(season_afterwards)"},
# )


mdf = md.fit()
print(mdf.summary())

print("AIC:", mdf.aic)
print("BIC:", mdf.bic)
print("Log-likelihood:", mdf.llf)

#%%
age_df = pd.DataFrame(mdf.params, columns = ["value"]).reset_index()

age_df = age_df[age_df["index"].str.contains("age")]
age_df["age"] = np.arange(21, 44)
age_df

(
    ggplot(age_df, aes(x = "age", y = "value"))
    + geom_point()
    + geom_smooth()
)
#%%
# Variance of the fixed-effect predictions
fixed_pred = mdf.model.exog @ mdf.fe_params.to_numpy()
var_fixed = np.var(fixed_pred)

# Random-intercept variance
var_random = float(mdf.cov_re.iloc[0, 0])

# Residual variance
var_residual = mdf.scale

# Marginal R²: fixed effects only
r2_marginal = var_fixed / (
    var_fixed + var_random + var_residual
)

# Conditional R²: fixed + random effects
r2_conditional = (
    var_fixed + var_random
) / (
    var_fixed + var_random + var_residual
)

print("Marginal R²:", r2_marginal)
print("Conditional R²:", r2_conditional)

#%%
# Overall fixed intercept
beta_0 = mdf.fe_params["Intercept"]

# Random intercept deviations for each group
random_intercepts = mdf.random_effects

age_intercepts = pd.DataFrame({
    "age_next": list(random_intercepts.keys()),
    "random_effect": [
        float(re.iloc[0])
        for re in random_intercepts.values()
    ]
})

age_intercepts["intercept"] = (
    beta_0 + age_intercepts["random_effect"]
)

display(age_intercepts.sort_values("age_next"))
# display(age_intercepts[age_intercepts["age_next"] == "kevin durant"])

#%%
age_intercepts["age_next"] = age_intercepts["age_next"].astype(float)
(
    ggplot(age_intercepts, aes(x = "age_next", y = "random_effect"))
    + geom_point()
    # + geom_line()
    + geom_smooth()
)

# pd.pivot_table(df, values = "WOWY RAPM", index = ["Player", "AGE"], columns = ["season"])