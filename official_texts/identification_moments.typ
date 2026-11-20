After much thought and consultation with economists, I believe that I can identify most parameters relating to NBA dynamics reasonably well through simple statistical models. These include player evolution, retirement, entering, and so on. However, the harder parameters relate to a team's utility function, and these are hard --- if not impossible --- to verify through regressions. Instead, I will use moment matching to discover the identify the best parameters. In the following document, I go through the most important parameters in need of identifiability and present some candidate moments. This is a non-exhaustive list open to critiques and suggestions.


Let's look the utility function $U$, which can be decomposed into a reward and a cost component $U = R_i - C_i$. The reward for agent $i$, $R_i(x)$ looks like this:

$
  R_i (x_i) = exp(-kappa (x_i - 1))
  + chi bold(1)[x_i <= 16],
$

Where $x_i$ is the agent's final position in the season standings. Here, $kappa$ encodes the benefit of climbing one position in the rankings. $chi$ is an indicator variable that serves as a bonus for making the playoffs.

$chi$ could be identified through moments that show how much teams at the margin of playoff qualification try to make it into the playoffs. Options include:

- Correlation between some impact metric and playing time late in the season for teams at different points in the standings. Basically $ EE["effort" | "position"]$.
  - The thought here is that teams at either the top or bottom ends of the standings can ease off on playing, as they either want to arrive rested for the playoffs (top teams) or tank as much as possible (bottom teams)
  - * Strengths*
    - Simple to calculate
    - Easy to interpret
  - *Difficulties*
    - In my simulation there is no injury risk, so teams are encouraged to play at full strength all the time (unless they are tanking). This might make it hard to match the moment.
    - In my simulation player ratings are constant throughout the season, changing only during the offseason. In the NBA a player's RAPM at the beginning and at the end of a season can be different, so I would have to decide which correlation to pick here --- between beginning of season RAPM (closer to how my model would calculate it) or at a specific moment in the season (better signal of RAPM in the NBA, but not as faithful to my model; also I don't know where I would find this data.)
    - Building on that, rookies have undefined RAPM at the beginning of the season. I could model the uncertainty around it, but that seems like a pain.
  
- The method detailed in the paper "On the Incentive Structure of Tournaments: Evidence from the National Basketball Association’s Draft Lottery".
  - Here, the author uses play-by-play data to look at the lineups teams put out and establishes an "efficient frontier". The return differential is how far teams are from this frontier.
  - * Strengths *
    - Accounts for variance-covariance of possible lineups
    - Backed by peer-reviewed research
    - Looks at whole lineups in a granular manner
    - There is code in GitHub available
  - * Weakenesses *
    - Unavailable for me as of the moment. Play-by-play data is not always freely available and my simulation doesn't use play-by-play simulation.
- Looking at whether teams are more likely to lose after elimination. This could offer some information of what $chi$ is worth once it is unatainable.
  - I could run some regressions and match coefficients on NBA versus simulated data. Something like $P("win" | "elimination") = "logit"(alpha + beta_1 "elimination" + beta_2 "win %" + beta_3 * "pre-season strength")$ done just before and after an elimination. Perhaps instead of a binary elimination column, a probability of elimination could be calculated. Alternatively, I could combine regression with the first bullet point and predict the correlation between player +/- and minutes using elimination as a predictor variable, or win percentage.
  - *Strengths*
    - Reasonably easy to create
    - Could be informative of other parameters as well
  - * Difficulties *
    - Requires knowing when a team is eliminated
    - Regression is a little difficult to properly specify. Needs more thought put into it.
- I could also match coefficients of another regression, such as probability of making it to the playoffs given the teams' games remaining, their win percentage (or win total, the interaction between both), and games behind the last-placed playoff team.
  - Formally, $P("playoffs") = "logit"(alpha + beta_1 "GP" + beta_2 "win %" + beta_3 "Games behind cutoff")$, or some such regression. 
  - I am not sure this provides much information on $chi$, but it could indirectly reveal some relevant information. Suppose teams in my simulation are much more encouraged to make the playoffs at any given position. Then, the probability of making the playoffs may be systematically higher in my simulation, which implies different coefficients.
  - *Strengths*
    - Easy to estimate.
    - Could be informative of other moments
  - *Weaknesses*
    - Not obviously relevant to the $chi$ parameter
- Claude's suggestion: playoff leverage. Compute by Monte-Carlo how much one win changes a team's playoff probabilities. So use some measure of minutes concentration or effort on this playoff leverage: $"effort" = "alpha" + beta_1 "leverage" + beta X$, where $X$ can be some further controls. Or, for example, we can say that leverage $L$ for team $i$ is: $L_i = P("playoffs" | "win next game") - P("playoffs" | "lose next game")$. I could estimate it via Monte-Carlo, perhaps. It would be 0 for already qualified teams and already eliminated teams, but significant for teams around the margin. That is a useful instrument to use for regressions on effort.

Now towards identifying $kappa$. It sets the incentive to climb the standings, at all points of the distribution. It encodes a relationship whereby being low in the standings is essentially the same reward, irrespective of where amongst the worst teams you are. Towards the top differences in rank become more salient. It is also possible to make the whole term linear instead of exponential.
- Payroll by projected rank. Compute the preseason strength rank of each team. Regress payroll on this rank with a flexible form (bins or a spline). A high $kappa$ gives a steep fall from the top teams to the middle teams.
  - *Strengths* 
    - Shows how much more teams are willing to pay to get a higher expected position
  - * Weaknesses *
    - Double-edged sword. This is also informative of the luxury tax parameters.
  
I am a little stuck for this parameter. I don't know other moments that can uniquely identify this and not $chi$. Most effort or leverage-based moments seem to add information about both.

Then we have the Cost function parameters, $C$. The function looks like this:

$
  C("salary"_i) = omega (max(0, "salary"_i - "cap")) ^ delta
$

I will probably remove either $omega$ or $delta$. Having both feels a little excessive. These are meant to replicate the NBA luxury salary cap. For now they are static, but I could also make them responsive to multi-years transgressions from the NBA, such that if a team is constantly above the threshold they get taxed more, as the real NBA does.

Moments:
- % of teams above the tax threshold in any given season.
  - * Strengths *
    - Very easy to calculate
    - Directly informative
  - * Weaknesses * 
    - Doesn't properly identify how much teams go over the tax.
- Amount by which teams go over the tax, given they are above the tax:
  - $EE[("salary" - "cap") / "cap" | "salary" - "cap" > 0]$.
  - * Strengths * 
    - Good information on $omega$
- Payroll histogram/discretised tax brackets. Share of teams in discrete payroll ranges above cap, like $[0, 120), [120, 125)$, $[125, 135)$, $[135+]$
  - * Strengths * 
    - Better than a binary percentage of teams above threshold. Maps and shows how incentivised teams are to go above tax, and by how much.
  
And finally, it is also important to identify $gamma$, the discount factor for the agents. In future, I might estimate a *distribution* of discount rates, like a $"Beta"(alpha, beta)$, to incorporate teams with shorter and longer horizons. For now, $gamma$ will not be allowed to vary.
Moments:
- Spearman correlation $rho$ of 1-year, 2-year, 3-year lags between win shares of teams.
  - * Strengths *
    - Easy to calculate
  - * Weaknesses *
    - Estimates of larger lags will probably be dependent on earlier lags
    - Doesn't uniquely separate $gamma$ from reward function parameters. $kappa$ and $chi$ have a big impact here.
- Histogram of team contract lengths (how many are 1-year, how many are 2-year)
  - * Strengths *
    - Shows forward planning quite well
  - * Weaknesses *
    - Getting real NBA contract data is harder than it seems; data is behind paywalls
- Average variance in team salaries in a 3/4-year window.
  - The thought behind this is that myopic GMs will have little variation in the salaries that they offer. They only try to win. Forward-looking GMs will have variation and cycles from year-to-year.
  - * Strengths *
    - Easy to calculate: You calculate this metric directly from annual team salary data across four consecutive seasons.
    - Clear strategic signal: General managers with a long-term plan adjust total team payroll across seasons to build strong rosters. Short-sighted managers keep total payroll constant from year to year.
    - Captures complete team lifecycle: This metric measures how teams alternate between low-cost rebuild phases and high-cost championship pushes.   
  - *Weaknesses*
    - Requires long data periods
    - Sensitive to unintended player exits: Unplanned player retirements can increase payroll volatility without active manager decisions.
