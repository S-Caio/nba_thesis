"""
tube_plot.py

Tube plot of a player-level quantity over seasons, as initial_code/models/sim_cohort_tube.py: per (episode, season)
take the p10, median and p90 across players; the line is the mean over episodes, the dark band holds 95% of episodes
(2.5-97.5%), and the light ribbon spans the mean p10 to the mean p90.

Optional `real`: one row per player-season of the real league (columns season, value). Simulated seasons are not
calendar seasons (the league does not start from a real season), so the real league is drawn as flat reference
lines: per quantile, the mean over the real seasons (dashed) and the min-max over them (band).

Optional `panel` column in the data: one facet per value (e.g. raw vs recentred); the real reference repeats in each.

Used by eval_scripts/plot_league.py and sim_study/analyse_episode_data_gt.py.
"""
import pandas as pd
from plotnine import (aes, facet_wrap, geom_hline, geom_line, geom_rect, geom_ribbon, geom_text, ggplot, labs,
                      scale_x_continuous, theme_minimal)

Q = {"p10": 0.1, "median": 0.5, "p90": 0.9}
SIM_COLOR, LIGHT, REAL_COLOR = "#08306B", "#6BAFD6", "#C0392B"


def season_quantiles(df, value, keys):
    """p10 / median / p90 of `value` across the rows of each `keys` group, long format (keys..., q, value)."""
    g = df.groupby(keys)[value]
    return (pd.concat({k: g.quantile(q) for k, q in Q.items()}, names=["q"])
            .rename("value").reset_index())


def tube(df, value, title, ylab, real=None):
    """df: one row per (episode, season, player) with column `value` (and optionally `panel`)."""
    panel = ["panel"] if "panel" in df else []
    per_ep = season_quantiles(df, value, ["episode", "season"] + panel)
    s = (per_ep.groupby(["season", "q"] + panel)["value"]
         .agg(mean="mean", lo=lambda v: v.quantile(0.025), hi=lambda v: v.quantile(0.975)).reset_index())
    outer = s.pivot_table(index=["season"] + panel, columns="q", values="mean").reset_index()
    last = s[s["season"] == s["season"].max()]
    seasons = sorted(s["season"].unique())

    p = ggplot(s, aes("season"))
    if real is not None:
        rq = season_quantiles(real, "value", ["season"]).groupby("q")["value"].agg(["mean", "min", "max"]).reset_index()
        rq["x0"], rq["x1"] = seasons[0] - 0.3, seasons[-1] + 0.3
        p += geom_rect(aes(xmin="x0", xmax="x1", ymin="min", ymax="max", group="q"), data=rq, inherit_aes=False,
                       fill=REAL_COLOR, alpha=0.12)
        p += geom_hline(aes(yintercept="mean"), data=rq, color=REAL_COLOR, linetype="dashed")
    p += geom_ribbon(aes(ymin="p10", ymax="p90"), data=outer, fill=LIGHT, alpha=0.2)
    p += geom_ribbon(aes(ymin="lo", ymax="hi", group="q"), fill=LIGHT, alpha=0.6)
    p += geom_line(aes(y="mean", group="q"), color=SIM_COLOR, size=1.2)
    p += geom_text(aes(y="mean", label="q"), data=last, nudge_x=0.45, size=9, color=SIM_COLOR)
    if panel:
        p += facet_wrap("~panel")
    sub = ("lines: mean over episodes of p10 / median / p90 across players; dark band: 95% of episodes;"
           "\nlight ribbon: mean p10 to mean p90")
    if real is not None:
        sub += "\nred: real NBA 2006-18 (dashed: mean over seasons, band: min-max over seasons)"
    return (p + scale_x_continuous(breaks=seasons, limits=(seasons[0] - 0.3, seasons[-1] + 0.9))
            + labs(title=title, subtitle=sub, x="Season", y=ylab) + theme_minimal())
