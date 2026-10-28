#import "@preview/booktabs:0.0.4": *
#show: booktabs-default-table-style
#import "@preview/algorithmic:1.0.7"
#import algorithmic: style-algorithm, algorithm-figure

#import "@preview/cetz:0.5.2"
#import "@preview/cetz-plot:0.1.4": plot, chart
#import "@preview/colorful-boxes:1.4.3": *
#show: style-algorithm
#show link: underline
#set page(numbering: "1")


#set heading(numbering: "1.1")

= The Model
The objective is to construct a simulation of a sports league based on the NBA. There are 30 agents, each playing the part of a team GM. They are able to *sign* players and set player *minute allocation*, which we will explore more in-depth later on. As of this moment, trades are not modeled, and neither are the playoffs, as they are surplus to requirements for this problem.

Each team can sign up to 10 players. A season starts when all teams have a minimum of 9 players.

In the following sections, I will go through the most important parts of the model. At specific junctures I will propose different options to solve a specific part of the modelling process, usually with the distinction between structural and reduced-form estimation. In short, reduced-form can be conceptualised as primarily statistical relationships. The main tools here are regressions and possibly quasi-experimental designs such as difference-in-differences, regression discontinuity designs, instrumental variables, and so on. Structural estimation imposes theory on the relationship between these variables. The researcher specifies functional forms and parameters through which one variable affects another. The parameters in structural estimation usually have to be estimated jointly with all other parameters of the strctural model in a grid-search#footnote("Economists have their special grid search called Simulated Method of Moments (SMM), so for any non-economist readers, just think of SMM as a type of grid-search.") or Bayesian manner.

== Players

The basic unit of the system consists of players. Each player $p$ can be described by the feature vector $bold(v_p)$, which holds three attributes: an ability/impact rating $r_p$, age $a_p$, and potential $o_p$:
$
bold(v_p) = vec(r_p, a_p, o_p)
$

=== Initial Conditions


Players enter the simulation with initial ability ratings and potential values drawn from lognormal distributions. Veterans and rookies may have different initial rating distributions, reflecting differences in their experience and current ability.

Let $g in {v, b}$ denote the player group, where $v$ represents veterans and $b$ represents beginners (rookies). The initial rating of player $p$ in group $g$ is distributed as

$
r_p^(0) | g ~ "LogNormal"(mu_(r,g), sigma_(r,g)).
$

Here, $mu_(r,g)$ and $sigma_(r,g)$ denote the location and scale parameters of the underlying normal distribution, respectively. Veteran ratings are drawn once, at the beginning of the simulation, whereas rookie ratings are drawn during each offseason. The same frequency applies to player ages, which are bounded below at 19. Formally,

$
  a_p = max(19, X_p),
  quad X_p | g ~ cal(N)(mu_(a, g), sigma_(a, g)^2).
$


where $mu_(a, g)$ and $sigma_(a, g)$ denote the location and scale parameters of the underlying normal distribution, respectively.

Player potential is initialised separately and is drawn from a lognormal distribution:

$
o_p ~ "LogNormal"(mu_o, sigma_o).
$

with $mu_o = 0$, such that the median of the lognormal becomes $exp(mu_0)=1$.

There is also a process at the beginning of the simulation to randomly assign players to teams, such that they have heterogeneity in their starting positions. There are some hyperparameters involved in this process as well, but they will not be discussed further in this document, as they are of secondary concern for the moment.

=== Player Evolution
The evolution of players is important in determining how incentivised teams are to invest in young talent versus old. It is a key part of the model, but questions remain on whether the distributions should be fit and identified together with all others in an SMM-style loop, or whether I can use reduced-form to estimate the dynamics of player lifecycles from data and hold it as a fixed input during the SMM loop. 

==== Version 1: Joint estimation in SMM loop

There are many possible specifications for the evolution of talent. It is difficult to know which is the correct way, but the following is one candidate given the parameters $(r_p, a_p, o_p)$. It introduces a function $f(a_p, psi)$ which corresponds to the age factor of a player. This could be any function that models a realistic growth path for players. One such candidate function will be shown later.


#algorithm-figure(
  "Player Evolution",
  vstroke: .5pt + luma(200),
  {
    import algorithmic: *
    Procedure(
      "Player Evolution",
      ($r_(p, t)$, $o_p$, $a_p$, $kappa_e$, $sigma_e$),
      {
        Comment[Take rating back into a normal, logged space]
        Assign[$x$][$log(r_(p, t))$]
        Assign[target][$f(a_p, psi) + log(o_p)$]
        Assign[$x_("new")$][$(1 - kappa_e) x + kappa_e dot "target" + N(0, sigma_e)$]
        Assign[$r_(p, t + 1)$][$exp(x_("new"))$]
        Return[$r_(p, t + 1)$]
      },
    )
  }
)

The algorithm first takes ratings back down into a normal, logged space. This is helpful because additive changes, when taken back into the exponential state, become de-facto multiplications. It helps keep the balance of the entire player distribution. The process basically interpolates between a target rating and where the player currently is, with some effect $kappa_e$ quantifying the strength of this relationship, plus some additive normal noise. When exponentiated back into the original scale, rating changes are in a percentage-change framework, which is consistent with the fat right tail of a lognormal distribution. In tests, purely additive player evolution struggled to keep the lognormal shape intact throughout the simulation, while this method was more stable.

As for the age curve $f(a_p, psi)$, one such candidate function is:

$f(a_p, psi) = cases(
  2 exp(-psi(27-a_p)) "if" a_p < 27,
  2 exp(-psi(a_p-27)) "if" a_p >= 27
)$

But it need not be exponential. Any realistic function could be tried here, be it linear, quadratic, exponential, or so on.

Overall, this model of player evolution allows for that fat right tail in the distribution, which is desirable in an NBA simulation, as the best players have an outsized impact on winning. Some of the parameters for the initial attribute draws, like $mu_(r, g)$, $sigma_(r, g)$, $mu_o$, $sigma_o$, could probably be estimated from data before running the SMM loop. This could be by using some sort of latent-factor model after I fix some parameters to reference values to ensure identifiability.

However, there are still quite a few parameters in this model which would be hard to identify. I struggle to think of data that could uniquely pin down $kappa_e$, $sigma_e$ and $psi$. Maybe some metrics like difference in impact metrics given age could do the trick, but I am not sure.

Another alternative is to estimate the model in reduced-form (regression), which would make fewer assumptions about how players evolve, with the relationship being easier to estimate in regression form.

==== Version 2: Reduced-form estimation

In the reduced-form variant, my strategy would be to pick an advanced metric, such as DARKO DPM, EPM, or RAPM, and estimate the change in a player's metric year-on-year. In this case, I would have some linear predictors, such as previous rating, age and/or years of experience. Then I could estimate a regression for an advanced metric in the form:

$
  y_(p, t) = alpha + rho y_(p, t - 1) + beta a_p + epsilon
$

For some fancier regressions, I could use a hierarchical model where age would be discretised and used as a random effect:

$
  y_(p,t) = alpha + rho y_(p,t-1)
  + gamma_(a_(p,t)) + epsilon_(p,t),
$
$
  epsilon_(p,t) ~ cal(N)(0, sigma_epsilon^2).
$

where $y_(p,t)$ denotes the performance metric of player $p$ in season $t$, $alpha$ is an intercept, and $rho$ captures the persistence of past performance. The term $gamma_(a_(p,t))$ represents the age-specific effect on current performance, while $epsilon_(p,t)$ captures unexplained variation. We could also add specific random player effects if the additional parameters are justified.

Rather than impose a linear relationship between age and performance, I would allow the age effects to vary flexibly across ages. To regularise these effects and exploit the fact that performance at nearby ages is likely to be similar, I would impose a first-order Gaussian random-walk prior:

$
  gamma_a | gamma_(a-1) ~ cal(N)(gamma_(a-1), tau_("age")).
$

To identify the intercept separately from the age effects, I would fix a reference age effect, for example $gamma_19 = 0$.

This model is easier to identify, as I would simply download real metrics and run this regression separately, then input the coefficients into my model. I might lose that nice right tail that I get from specifying the lognormal, but perhaps that isn't borne out in the data anyway #footnote("Correction: I downloaded some data and I can see that indeed there is a long right tail for my metric of choice (RAPM), though it is not as dramatic as my lognormal, previously."). 

Another question is how Bayesian do I go. Would I input the whole posterior distribution into my simulations, or could I simply use the posterior median? In a sense there is no point in going Bayesian if I will revert back to point estimates, but I don't know whether frequentist packages accept random walks like in the age prior. 

Furthermore, the impact ratings that I would use as the target for my regressions were not made to be added or compared the same way I do in my simulations. Questions remain on whether I would be measuring something real, or misusing these impact metrics.

Lastly, there is the question of selection bias. I would only observe the ratings of those good enough to be in the NBA. The distribution is thus left-censored, in that I cannot observe the ratings of the truly bad players. This would lead to an overestimation of $mu_(r, g)$.


=== Player exit and drafting

==== Outgoing Players (structural estimation)

Players have an associated retirement risk $xi_p$ which is a function of their age:

$
xi_p = exp((a_p - 35) / k)
$

Here $35$ is chosen somewhat arbitrarily as the age at which risk $xi_p$ crosses 1 and starts growing rapidly, but it need not be the case. The $k$ parameter controls how steep the curve is.

A fixed number of players (set at 60) retire each season. This is done in order to ensure a constant size of the player cohort (easier for a neural network to operate on#footnote("This could be changed with a Deep Sets neural network if needed.")) The probability of retirement $Xi_p$ then is calculated as:
$
  Xi_p = xi_p/(sum_p xi_p)
$

After the selected player retire, 60 rookies are inducted in their place.


==== Reduced-form option
In the above option there are some tunable parameters which we would also need to identify via SMM. Another option is to again use reduced-form. In the reduced-form variant, I would estimate player exit probabilities directly from historical data using a discrete-time survival model. Let $D_(p,t)$ be an indicator equal to one if player $p$ exits the league between seasons $t$ and $t+1$, conditional on being active in season $t$. The probability of exit is modelled as

$
  D_(p,t) ~ "Bernoulli"(h_(p,t)),
$

$
  h_(p,t) = 1 / (1 + exp(-eta_(p,t))),
$

$
  eta_(p,t) = alpha + gamma_(a_(p,t))
  + beta_r r_(p,t).
$

Here, $h_(p,t)$ denotes the conditional probability of exit, $alpha$ is an intercept, $gamma_(a_(p,t))$ captures the age-specific effect on exit risk, and $beta_r$ captures the relationship between current ability and exit risk. If higher ratings indicate better players, I would generally expect $beta_r < 0$, conditional on age.

As in the player-performance regression, I allow the age effects to vary flexibly across ages while regularising them through a first-order Gaussian random-walk prior:
$
  gamma_a | gamma_(a-1)
  ~ cal(N)(gamma_(a-1), tau_gamma^2)
$



=== Incoming players
As already mentioned, rookies replace the 60 outgoing players in the roster. Teams *do not* have direct control over who they draft. Currently, they draft the highest-potential player currently available in the draft class. Noise could be added to this measurement as well, even as private signals to each agent.

Moving to a reduced-form approach on the ratings side would mean that the potential attribute is no longer available. As such, teams would then draft based on some noisy view of the player's current rating. Age could also play a factor but this line of thinking still needs to be developed.

#figure(
  colorbox(
    title: "Note",
    color: "green",
    radius: 2pt,
    width: auto,
  )[
    Draft mechanism is the main policy which I will change in my simulation. For the initial training phase, teams will have their picks determined by a process similar to the NBA draft process that ran in the 2006-2018 period.
  ]
)

Important to highlight here is that, at least for now, the initial setup for incoming rookies assumes independence between age and rating. This may not be the case in real life, as younger players may have lower ratings due to inexperience and whatnot. Teams also may prefer these younger rookies in hopes of having more untapped potential available.

=== Team Signings
Teams offer contracts of different lengths and monetary sizes to players, where the options are discretised for simplicty. Players choose the teams that offer them the most guaranteed money ($"length" dot "years"$), with tiebreaks broken at random. 

Teams have to be mindful of salary tax thresholds when making decisions. Past the first threshold, set at 100, teams can only re-sign their own players to contracts ("Bird exceptions"), not players in the open market. The second threshold, at 120, is where the luxury tax starts kicking in.

== Game Simulation

After players are signed into teams the season starts. Within a season teams have the power to set minutes rotations for their players. Let $bold(m_i)$ denote the selected minute distribution for team $i$. and let $bold(r)_(i)$ be the (sorted) vector of ratings of players $p$ signed by team $i$. Then, the strength rating of team $i$, $s_i$, is simply the dot product between the minutes allocation and the rating vector:

$
s_i = bold(m_i)^T bold(r_i)
$

Games are then simulated based on the difference in team strength. Let $W_(i,j)$ be an indicator equal to one if team $i$ defeats team $j$, and zero otherwise. The outcome is determined by

$
  W_(i, j) = cases(
    1 "if" s_i - s_j + epsilon_(i, j) > 0,
    0 "otherwise",
  ),
$
$
  epsilon_(i, j) ~ "Logistic"(0, sigma_l).
$

=== Player rotations

Let's go a little more in-depth into the choice of minute allocation $bold(m_i)$. There are two templates for minute allocations, $bold(m_i^s)$, where $s$ stands for the strongest possible lineup, and $bold(m_i^w)$, which is the weakest possible lineup. Teams choose a $lambda in [0, 1]$ which interpolates between both extremes:

$
bold(m_i) = lambda bold(m_i^s) + (1 - lambda) bold(m_i^w)
$

Clearly, the choice of $bold(m_i^s)$ and $bold(m_i^w)$ is quite important. To bring in real data into the model, I downloaded the minutes distribution of all regular-season games from 2006 to 2018. Then I ranked the players in each team with the most minutes in every game, and calculated the median number of minutes each rank obtained. Concretely, what is the median number of minutes that the player with the most minutes in any given game plays, what is the median for the second ranked, and so on. The result is a valid minutes distribution, in that they sum up to 240 minutes and no player plays more than 48 minutes. $bold(m_i^s)$ is set to this minutes allocation in such a way that the best player plays the most; $bold(m_i^w)$ is its mirror image, where the minutes distribution is reversed.

For the simulation, $bold(m_i)$ is normalised, such that the minutes are percentages of the game played. This turns the $s_i$ calculation into a weighted average of player ratings.

Important to note here is that teams do not choose the minutes of every individual player. That would require fine-grained control from agents which complicates analysis later on and adds complexity when coding. This approach balances simplicity with data-driven realism.

== Utility and the agent's problem

As in most economic applications, each agent attempts to find a policy $pi$ that maximises the expected discounted sum of utilities, adjusting for other teams' actions, $pi_(-i)$:

$
  pi_i^* = arg max_(pi_i)
  EE_(pi_i, pi_(-i)) [
    sum_(t=0)^T gamma^t U_(i,t)
  ].
$

The reward function is set to be a function of team $i$'s finishing position, $x_i in {1, ..., 30}$, along with an extra bonus $chi$ if teams make the playoffs:

$
  R_i (x_i) = exp(-kappa (x_i - 1))
  + chi bold(1)[x_i <= 16],
$

Which in effect, looks like this:
#figure(
  cetz.canvas({
    import cetz.draw: *

    set-style(
      axes: (
        grid: (stroke: gray + 0.4pt),
      ),
    )

    plot.plot(
      size: (12, 7),

      x-min: 1,
      x-max: 30,

      y-min: 0,
      y-max: 1.5,

      x-label: [League position],
      y-label: [Reward],

      x-ticks: (1, 5, 10, 16, 25, 30),
      x-tick-step: none,
      y-ticks: (0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4),
      y-tick-step: none,

      x-grid: "major",
      y-grid: "major",

      legend: "inner-north-east",

      {
        plot.add(
          domain: (1, 16),
          x => calc.exp(-0.15 * (x - 1)) + 0.25,
          label: [$R(p) = exp(-kappa(p-1)) + chi$],
        )

        plot.add(
          domain: (17, 30),
          x => calc.exp(-0.15 * (x - 1)),
          label: [$R(p) = exp(-kappa(p-1))$],
        )
      }
    )

    // Bracket showing the playoff bonus at position 16.
    // These are approximate canvas coordinates; adjust if needed.
    let y = calc.exp(-0.15 * (16 - 1))

    line(
      (6.25, y + 0.25),
      (6.25, y + 1.5),
      stroke: black + 1pt,
    )

    line(
      (6.25, y + 0.25),
      (6.5, y + 0.25),
      stroke: black + 1pt,
    )

    line(
      (6.25, y + 1.5),
      (6.5, y + 1.5),
      stroke: black + 1pt,
    )

    content(
      (6.4, y + 1),
      [$chi = 0.25$],
      anchor: "west",
    )
  }),
  caption: [Utility/reward function. The playoff bonus $chi$ applies to teams finishing in positions 1--16. $kappa$ set to 0.15 and $chi$ to 0.25 for illustrative purposes.]
)

We also have a cost for teams if they go past the salary cap: 

$
  C("salary"_i) = omega (max(0, "salary"_i - upsilon)) ^ a
$

Here $upsilon$ is the luxury tax thereshold and it is simply set to 120. $omega$ and $a$ control how important deviations from the tax are. They could be identified by the percentage of teams that sit above the tax, for example. In reality, tax rates are heavier for repeater teams, but I don't know if that is worth modelling.

The utility at the end of a season then simply becomes:

$
U(x_i, "salary"_i) = R_i(x_i) - C_i("salary"_i)
$


RL is important application here because it implicitly computes expectations of other players' actions and reacts accordingly.

The challenge in this situation is to identify the parameters $kappa$ and $chi$. As a simple discontinuity in the available reward, $chi$ should be identifiable from some moments around the playoff qualification boundary. This could be the correlation between player ratings and their minutes at different points in the season, for example. Or whether teams use their best lineups given their standing at each point in the season, like in #link(" https://link.springer.com/article/10.1057/s41302-024-00272-7")[this] paper. I could also estimate, from a team's $s_i$, how likely they were in a season to make the playoffs. I could match coefficients in that way. $kappa$ is a harder parameter to identify, as it encodes the preference for achieving a higher position in the rankings. Perhaps similar effort metrics can still identify them.

= Summary
== Parameter table
#table(
  columns: (auto, 1fr, 1.6fr, auto),
  [*Parameter*], [*Description*], [*How to identify*], [*Reduced-form available?*],

  [$mu_(r, g), sigma_(r, g)$],
  [Mean and variance of (log)normal distribution from which we draw ratings],
  [Advanced player impact metrics regression; Latent factor models],
  [$checkmark$],

  [$mu_(a, g), sigma_(a, g)$],
  [Mean and variance of player ages],
  [Simple summary statistics of player ages],
  [$checkmark$],

  [$sigma_o$ ($mu_o = 0$ fixed)],
  [Dispersion of the (log)normal potential distribution; $mu_o$ is normalised so the median potential is 1],
  [SMM/GP estimation; moments unknown. Candidates: dispersion of long-run (peak-age) ratings, share of players reaching star-level ratings],
  [$crossmark$],

  [$psi$],
  [Age curve coefficient: how quickly the target rating falls away from the age-27 peak],
  [SMM/GP estimation; mean year-on-year rating change by age (young players rising, old players declining), age at which average ratings peak],
  [$crossmark$ (replaced by $gamma_a$)],

  [$kappa_e, sigma_e$],
  [Speed of adjustment towards the target rating, and std. dev. of the shocks to (log) rating],
  [Year-on-year autocorrelation of ratings; variance of year-on-year changes (overall and by age); variance of the rating distribution at a given age],
  [$crossmark$],

  [$k$],
  [Steepness of the retirement-risk curve in age],
  [Mean/median retirement age; share of players retiring at 33+; exit hazard by age],
  [$checkmark$ (survival model, $gamma_a$ and $beta_r$)],

  [$bold(m^s), bold(m^w)$],
  [Strongest and weakest minute templates],
  [Median minutes by within-team minutes rank, 2006--2018 box scores (already constructed)],
  [$checkmark$ (direct from data)],

  [$sigma_l$],
  [Scale of the logistic noise in game outcomes (how random games are given the strength gap)],
  [Slope of a logit of game outcomes on strength difference; std. dev. of season win totals; share of upsets by strength gap; home/away-neutral win probabilities by rating gap],
  [$crossmark$],

  [$chi$],
  [Bonus utility from making the playoffs],
  [Behaviour around the playoff cutoff: lineup strength/minute concentration of teams near 8th/10th seed late in the season; relationship between $s_i$ and playoff probability],
  [$crossmark$],

  [$kappa$],
  [Rate at which utility decays with league position (preference for finishing higher)],
  [Effort/investment gaps between top and bottom teams; how much teams push their best lineups as a function of standing; payroll and signing intensity by position],
  [$crossmark$],

  [$omega, a$],
  [Linear and exponential coefficients for luxury tax strength],
  [% of teams sitting above tax in any given season],
  [$crossmark$],

  [$gamma$],
  [Agents' discount factor],
  [Typically calibrated (e.g. 0.9--0.99) rather than estimated; sensitivity checks],
  [$crossmark$],
)

== Questions
- Should I model injury risk/fatigue? Teams are currently encouraged to play at full strength all of the time, irrespective of whether the team is the top seed or fighting for playoff qualification. Turning on some sort of injury risk which is responsive to the amount of minutes played could be interesting.
- Should I have differential tax rates for teams that sit above the tax in consecutive years, as the NBA does?
- Reduced form or SMM for:
  - Player ratings and evolution
  - Retirement risk
- If I use reduced-form, should I go Bayesian? And in that case, how do I use the posterior distributions in my simulation? As in, do I allow agents to see the parameter draws in any given episode, or do I have agents which are blind to these parameters? The hope is they would develop realistic and robust policies with this environment uncertainty, but perhaps this introduces too much noise and learning ceases to be efficient.
