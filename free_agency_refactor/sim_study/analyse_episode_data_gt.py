#%%
import pandas as pd
import numpy as np
from plotnine import *
from scipy.stats import gaussian_kde

episode_data = pd.read_csv("generated_data/episode_data_ground_truth.csv")

x_grid = np.linspace(0, 1, 200)
rng = np.random.default_rng(42)

trace_data = []
average_data = []

for season, season_data in episode_data.groupby("season"):

    # Sample episodes for visualization
    episodes = season_data["episode"].unique()
    sampled = rng.choice(episodes, min(50, len(episodes)), replace=False)

    # Calculate KDEs for sampled episodes only
    for episode in sampled:
        values = season_data.loc[
            season_data["episode"] == episode, "win_pct"
        ].to_numpy()

        density = gaussian_kde(values)(x_grid)

        trace_data.append(pd.DataFrame({
            "win_pct": x_grid,
            "density": density,
            "season": str(season),
            "episode": episode
        }))

    # Calculate average KDE for ALL episodes in this season
    episode_densities = []

    for _, group in season_data.groupby("episode"):
        episode_densities.append(
            gaussian_kde(group["win_pct"].to_numpy())(x_grid)
        )

    average_data.append(pd.DataFrame({
        "win_pct": x_grid,
        "density": np.mean(episode_densities, axis=0),
        "season": str(season)
    }))

trace_data = pd.concat(trace_data, ignore_index=True)
average_data = pd.concat(average_data, ignore_index=True)

(
    ggplot()
    + geom_line(
        data=trace_data,
        mapping=aes(x="win_pct", y="density", group="episode"),
        color="#808080",
        alpha=0.15,
        size=0.4
    )
    + geom_line(
        data=average_data,
        mapping=aes(x="win_pct", y="density"),
        color="black",
        size=1.1,
        linetype="dashed"
    )
    + facet_wrap("~season")
    + labs(
        title="Episode-level win percentage distributions",
        subtitle="Individual episode KDEs (grey) and mean episode KDE (black dashed)",
        x="Win percentage",
        y="Density"
    )
    + theme_minimal()
    + theme(figure_size=(14, 8))
)