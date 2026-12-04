#%%
import pandas as pd
import numpy as np
from scipy.stats import energy_distance, wasserstein_distance
from which_dist_func_utils import shape_distance, clean_real_data
from plotnine import *
import datetime

today = datetime.datetime.today().strftime("%d_%m_%y")

print(f"Hello, today is {today}")

#%%
# Loading data from leagues
nba = clean_real_data(pd.read_csv("../../initial_code/data/processed/nba_team_historical_percentiles.csv"))
nba.rename({"real_season" : "season"}, axis = 1, inplace=True)
nba["GP"] = [82 if season != "2011-12" else 66 for season in nba["season"]]

nhl = pd.read_csv("../../initial_code/data/processed/nhl_data.csv")
euro = pd.read_csv("../../initial_code/data/processed/euroleague_data.csv")

# Loading simulation data
sims = pd.read_csv("../generated_data/episode_data.csv")
sims["GP"] = 82
#%%
def noll_scully_ratio(series, gp):
    isd = 0.5 / (np.sqrt(gp))
    return series.std(ddof = 0) / isd

def adjust_for_nsd(df, gp_name = "GP"):
    nsd_by_season = (
        df.groupby("season")
            .apply(lambda g: noll_scully_ratio(g["win_pct"], g[gp_name].iloc[0]))
            .rename("nsd")
    )

    df = df.merge(nsd_by_season, on="season", how="left")
    df["win_pct_adj"] = (df["win_pct"] - 0.5) / df["nsd"]
    return df

nba = adjust_for_nsd(nba)
nhl = adjust_for_nsd(nhl)
euro = adjust_for_nsd(euro)
sims = adjust_for_nsd(sims)
#%%
def obtain_differences(league_df, sim_df, dist_func = energy_distance, estimator = np.mean):
    league_data = {
        season : data["win_pct_adj"].to_numpy()
        for season, data in league_df.groupby("season")
    }


    sim_data = {
        season : data["win_pct"].to_numpy()
        for season, data in sim_df.groupby(["episode", "season"])
    }
    
    distances = []
    for league_season, single_league_data in league_data.items():
        for sim_season, single_sim_data in sim_data.items():
            d = shape_distance(single_league_data, single_sim_data, distance_func = dist_func)
            distances.append(d)

    distances = np.asarray(distances)

    observed_estimator = estimator(distances)
    observed_std = np.std(distances)
    n = len(distances)
    standard_error = observed_std / np.sqrt(n)

    return distances, observed_estimator, standard_error


def bootstrap_distances(distances, B = 500, estimator = np.mean):
    boot_dist_list = np.empty(B)
    for boot in range(B):
        boot_distances = np.random.choice(distances, size = len(distances), replace = True)
        boot_dist_list[boot] = estimator(boot_distances)

    return boot_dist_list

#%%
print("Pre-computing distances")
nba_diffs, nba_obs_mean, nba_obs_se = obtain_differences(nba, sims)
nhl_diffs, nhl_obs_mean, nhl_obs_se = obtain_differences(nhl, sims)
euro_diffs, euro_obs_mean, euro_obs_se = obtain_differences(euro, sims)

#%%
league_dists = {"NBA" : nba_diffs, "NHL" : nhl_diffs, "Euroleague" : euro_diffs}

boot_data = []
for league, distances in league_dists.items():
    estimator_distribution = bootstrap_distances(distances)

    boot_data.append(
        pd.DataFrame({
            "League": league,
            "Bootstrap": np.arange(len(estimator_distribution)),
            "Estimator": estimator_distribution
        })
    )

boot_data = pd.concat(boot_data)

#%%

p_density = (
    ggplot(boot_data, aes(x = "Estimator", fill = "League"))
    + geom_density(alpha = 0.5)
    + theme_bw(base_size=18)
    + theme(figure_size=(12, 8))
    + labs(title = "Mean Energy distance of the win % distribution between real-life leagues and simulations",
           subtitle = "Bootstrapped intervals")
)

p_density.show()


#%%

observed_df = pd.DataFrame({
    "League" : ["NBA", "NHL", "Euroleague"],
    "Mean Energy Distance" : [nba_obs_mean, nhl_obs_mean, euro_obs_mean],
    "SE" : [nba_obs_se, nhl_obs_se, euro_obs_se]
})

observed_df["lower"] = observed_df["Mean Energy Distance"] - 1.96 * observed_df["SE"]
observed_df["upper"] = observed_df["Mean Energy Distance"] + 1.96 * observed_df["SE"]

p_bar = (
    ggplot(observed_df, aes(x = "League", y = "Mean Energy Distance"))
    + geom_col(fill = "steelblue")
    + geom_errorbar(aes(ymin = "lower", ymax = "upper"))
    + theme_bw(base_size = 18)
    + theme(figure_size=(12, 8))
    + labs(title = "Mean Energy Distance", subtitle="Between real sports league seasons and simulations")
)

p_bar.show()
p_bar.save(f"generated_plots/league_distances_bar_{today}.pdf")



#%%

def distance_within_league(league_df, dist_func = energy_distance, estimator = np.mean):
    league_data = {
        season : data["win_pct_adj"].to_numpy()
        for season, data in league_df.groupby("season")
    }

    distances = []
    for league_season1, league_data1 in league_data.items():
        for league_season2, league_data2 in league_data.items():
            if league_season1 == league_season2:
                continue

            d = shape_distance(league_data1, league_data2, distance_func = dist_func)
            distances.append(d)

    distances = np.asarray(distances)

    observed_estimator = estimator(distances)
    observed_std = np.std(distances)
    n = len(distances)
    standard_error = observed_std / np.sqrt(n)

    return distances, observed_estimator, standard_error


nba_within_dists, nba_within_mean, nba_within_se = distance_within_league(nba)
nba_within_boot = bootstrap_distances(nba_within_dists)
nba_within_boot_data = pd.DataFrame({
    "League" : "Within NBA",
    "Bootstrap" : np.arange(len(nba_within_boot)),
    "Estimator" : nba_within_boot
}
)

sim_v_nba_boot = boot_data[boot_data["League"] == "NBA"].copy()
sim_v_nba_boot["League"] = ["Sim vs NBA" for i in sim_v_nba_boot["League"]]

combined_df = pd.concat([nba_within_boot_data, sim_v_nba_boot])

p_density = (
    ggplot(combined_df, aes(x = "Estimator", fill = "League"))
    + geom_density(alpha = 0.5)
    + theme_bw(base_size = 18)
    + theme(figure_size = (12, 8))
    + labs(
        title = "Bootstrapped distribution of mean energy distance",
        subtitle = "Within NBA seasons and between NBA seasons and simulated seasons",
        x = "Mean Energy Distance",
        y = "Density"
    )
)

p_density.show()
p_density.save(f"generated_plots/within_nba_vs_simmed_density_plot_{today}.pdf")

pct_real_lower_than_simmed = np.mean(nba_within_boot_data["Estimator"] < sim_v_nba_boot["Estimator"])

print(f"The percentage of bootstrapped estimators where the distance within NBA seasons was\nlower than between simmed seasons and NBA seasons is: {pct_real_lower_than_simmed:.4f}")



#%%
nba_within_observed_data = pd.DataFrame({
    "League" : "Within NBA",
    "Mean Energy Distance" : nba_within_mean,
    "SE" : nba_within_se
}, index = [0])

nba_within_observed_data["lower"] = nba_within_observed_data["Mean Energy Distance"] - 1.96 * nba_within_observed_data["SE"]
nba_within_observed_data["upper"] = nba_within_observed_data["Mean Energy Distance"] + 1.96 * nba_within_observed_data["SE"]

observed_df = pd.concat([observed_df, nba_within_observed_data]).reset_index(drop = True)
observed_df
#%%

observed_df_only_nba = observed_df[observed_df["League"].isin(["NBA", "Within NBA"])]
observed_df_only_nba["League"] = np.where(observed_df_only_nba["League"] == "NBA", "Sim vs NBA", "Within NBA")

p_bar = (
    ggplot(observed_df_only_nba, aes(x = "League", y = "Mean Energy Distance"))
    + geom_col(fill = "steelblue")
    + geom_errorbar(aes(ymin = "lower", ymax = "upper"))
    + theme_bw(base_size = 18)
    + theme(figure_size=(12, 8))
    + labs(title = "Mean Energy Distance", subtitle="Between real sports league seasons and simulations")
)

p_bar = (
    ggplot(observed_df_only_nba, aes(x = "League", y = "Mean Energy Distance", ymin = "lower", ymax = "upper"))
    + geom_pointrange(size = 1)
    + theme_bw(base_size = 18)
    + theme(figure_size=(12, 8))
    + labs(title = "Mean Energy Distance", subtitle="Between real sports league seasons and simulations")
)

p_bar.show()

observed_df_only_nba.set_index("League", inplace = True)

lower_simmed_v_nba = observed_df_only_nba.loc["Sim vs NBA", "lower"]
upper_within_nba = observed_df_only_nba.loc["Within NBA", "upper"]

print(f"Lower band of NBA vs Simmed distance within 95% CI of Within NBA distance? {lower_simmed_v_nba < upper_within_nba}")

