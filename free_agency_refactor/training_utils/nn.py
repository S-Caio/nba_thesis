import numpy as np
import torch
import torch.nn as nn

from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.utils.annotations import override
from ray.rllib.utils.torch_utils import FLOAT_MIN

from free_agency.constants import (LeagueConfig, NUM_LINEUP_OPTIONS, OBS_PLAYER_COLS, TEAM, RATING, AGE,
                                   DRAFT_PICK_NUMBER, IS_ROOKIE, BIRD_TEAM, BELIEF_VAR)

# --- Input scaling ----------------------------------------------------------------------------------------
# The env gives observations in real units; every input is scaled here, in one place, as (x - centre) / scale.
# Fixed constants rounded from the spread over a simulated 10-season episode. This is input scaling for
# optimisation only: it changes nothing the policy can learn.
_CFG = LeagueConfig()

# Market, per player (column of the observed market -> (centre, scale)). The RATING column holds the BELIEF.
# TEAM, CONTRACT_LEN, SALARY and OFFERS are always 0 for listed players and are dropped; a "filled" channel
# marks real players, and empty slots are all zeros.
MARKET_SCALING = {
    RATING: (0.0, 2.0),              # belief, sd ~1.8
    AGE: (27.0, 5.0),                # mean ~29, sd ~4
    DRAFT_PICK_NUMBER: (0.0, 60.0),  # 1-61
    IS_ROOKIE: (0.0, 1.0),
    BIRD_TEAM: (0.0, 1.0),           # 1 = I hold this player's Bird rights
    BELIEF_VAR: (3.0, 1.0),          # mean ~3.2, sd ~0.9
}

# Team context (observation key -> (centre, scale)); keys not listed are already unit-sized and pass as they are.
TEAM_KEYS = ["my_team", "my_team_rating", "relative_team_strength", "my_team_avg_age", "n_players_team",
             "n_players_team_relative", "win_pct", "team_salary", "standing", "has_history", "games_played_pct",
             "win_pct_history", "rating_history", "history_mask", "cap_projection", "phase"]
TEAM_SCALING = {
    "my_team": (0.0, 2.0),                  # beliefs, sd ~1.5
    "my_team_rating": (0.0, 5.0),           # sum of beliefs, sd ~4.3
    "rating_history": (0.0, 5.0),           # sd ~3.9
    "relative_team_strength": (0.0, 5.0),   # team belief sum minus league mean
    "my_team_avg_age": (26.0, 2.0),         # mean ~26, sd ~1
    "n_players_team": (0.0, 10.0),
    "team_salary": (0.0, _CFG.salary_cap),  # $M -> share of the cap
    "cap_projection": (0.0, _CFG.salary_cap),
    "standing": (0.0, _CFG.n_teams),        # rank -> share of the league
}
HISTORY_KEYS = ("win_pct_history", "rating_history")   # zeroed where history_mask is 0


class FreeAgencyMaskedModel(TorchRLModule, ValueFunctionAPI):
    """
    Policy and value network for the Dict observation of FreeAgencyEnv (env_parallel.py).

    Offers are scored by a SHARED player scorer: every market slot i gets its 40 offer scores
    (salary x length) from the same small network applied to [e_i, t], where e_i is that player's
    embedding and t the team context. Nothing in the network is specific to a slot.

        e_i   = Conv1d over the scaled market (sorted by belief), one 64-d embedding per slot
        t     = trunk([mean of e_i over filled slots, team features])
        score(i, salary, length) = scorer([e_i, t])[salary, length]
        pass + lineup scores      = other_head(t)
        value                     = value_layer(t)

    Action order matches contracts.decode_flat_action: slot * (n_sal * n_len) + salary * n_len + length,
    then pass, then the lineups.
    """

    def setup(self):
        super().setup()
        self.orig_space = getattr(self.observation_space, "original_space", self.observation_space)
        self.n_free_agents = self.orig_space["free_agents"].shape[0]

        # Market scaling as tensors (buffers move with the module to the GPU)
        self.team_col = OBS_PLAYER_COLS.index(TEAM)   # -1 in this column marks an empty market slot
        cols = list(MARKET_SCALING)
        self.register_buffer("mkt_idx", torch.tensor([OBS_PLAYER_COLS.index(c) for c in cols]))
        self.register_buffer("mkt_centre", torch.tensor([MARKET_SCALING[c][0] for c in cols]))
        self.register_buffer("mkt_scale", torch.tensor([MARKET_SCALING[c][1] for c in cols]))
        n_market_channels = 1 + len(cols)   # filled flag + scaled columns

        self.n_offer_types = len(_CFG.salary_ranges) * len(_CFG.contract_lengths)   # 8 salaries x 5 lengths
        self.n_other = 1 + NUM_LINEUP_OPTIONS                                         # pass + lineups
        assert self.n_free_agents * self.n_offer_types + self.n_other == self.action_space.n, \
            "action space does not match LeagueConfig: salary/length grid or lineup count changed"

        player_embed_dim = 64
        conv_hidden = self.model_config.get("conv_hidden", 64)
        hidden = 128

        # Per-player embedding; the market is sorted by belief, so the width-3 filter also sees neighbours.
        self.player_conv = nn.Sequential(
            nn.Conv1d(n_market_channels, conv_hidden, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.Conv1d(conv_hidden, player_embed_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(),
        )

        team_raw_dim = sum(int(np.prod(self.orig_space[k].shape)) for k in TEAM_KEYS)
        self.team_encoder = nn.Sequential(
            nn.Linear(team_raw_dim, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(),
        )

        # Context t from the market summary and the team
        self.trunk = nn.Sequential(
            nn.Linear(player_embed_dim + hidden, 256),
            nn.LeakyReLU(),
            nn.Linear(256, hidden),
            nn.LeakyReLU(),
        )

        # Shared scorer: [e_i, t] -> 40 offer scores for player i (same weights for every slot)
        self.scorer = nn.Sequential(
            nn.Linear(player_embed_dim + hidden, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, self.n_offer_types),
        )
        self.other_head = nn.Linear(hidden, self.n_other)
        self.value_layer = nn.Linear(hidden, 1)

    def _scaled_market(self, free_agents):
        """(B, n_free_agents, n_cols) raw market -> (B, n_free_agents, channels) scaled; empty slots all zero."""
        filled = (free_agents[..., self.team_col] != -1).float().unsqueeze(-1)
        x = (free_agents[..., self.mkt_idx] - self.mkt_centre) / self.mkt_scale
        return torch.cat([filled, x * filled], dim=-1), filled

    def _scaled_team(self, obs):
        mask = obs["history_mask"].float()
        parts = []
        for k in TEAM_KEYS:
            centre, scale = TEAM_SCALING.get(k, (0.0, 1.0))
            x = (obs[k].float() - centre) / scale
            if k in HISTORY_KEYS:
                x = x * mask
            parts.append(x.reshape(x.shape[0], -1))
        return torch.cat(parts, dim=-1)

    def _encode(self, batch):
        """Player embeddings (B, n_free_agents, 64), context t (B, 128) and the action mask."""
        obs = batch[Columns.OBS]
        market, filled = self._scaled_market(obs["free_agents"].float())

        emb = self.player_conv(market.permute(0, 2, 1)).permute(0, 2, 1)       # (B, n_free_agents, 64)
        market_summary = (emb * filled).sum(1) / filled.sum(1).clamp(min=1.0)  # mean over filled slots only
        team_feat = self.team_encoder(self._scaled_team(obs))

        t = self.trunk(torch.cat([market_summary, team_feat], dim=-1))
        return emb, t, obs["action_mask"].float()

    @override(TorchRLModule)
    def _forward(self, batch, **kwargs):
        emb, t, action_mask = self._encode(batch)
        ctx = t.unsqueeze(1).expand(-1, emb.shape[1], -1)                 # (B, n_free_agents, 128)
        offers = self.scorer(torch.cat([emb, ctx], dim=-1))               # (B, n_free_agents, 40)
        offers = offers.reshape(offers.shape[0], -1)                      # slot-major, as decode_flat_action
        logits = torch.cat([offers, self.other_head(t)], dim=-1)          # (B, n_actions)
        logits = logits + torch.clamp(torch.log(action_mask), min=FLOAT_MIN)
        return {Columns.ACTION_DIST_INPUTS: logits}

    @override(ValueFunctionAPI)
    def compute_values(self, batch, embeddings=None):
        _, t, _ = self._encode(batch)
        return self.value_layer(t).squeeze(-1)
