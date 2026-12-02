# nba_thesis
The project aims to construct a simulation of NBA GM decisions, particularly pertaining to signing players and tanking within a season (resting good players to purposefully lose and get good draft picks). Agents learn through reinforcement learning, in what constitutes a multi-agent reinforcement learning problem.

Model parameters are estimated in one of two ways. Phenomena easily observed in data, such as player evolutions from year-to-year or player exits are modeled with reduced-form models. Deeper, structural parameters concerning utility are estimated through moment matching (work-in-progress).

For now, agent decision concern off-season signing of free agents and within-season playing decisions. Trades are not yet modeled but we aim to get there at some point. First, we want to make sure we get the existing mechanics right.
