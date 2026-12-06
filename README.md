# Fictitious play in repeated Rock-Paper-Scissors

An agent for the repeated Rock-Paper-Scissors (RRPS) benchmark of Lanctot et al. (2023), built from fictitious play. It averages **+224 per 1,000-throw match** against the benchmark's 43 bots, which places it **4th of 44** when ranked with them, behind greenberg, iocainebot and phasenbott.

## Background

One throw of Rock-Paper-Scissors has a known solution: play uniformly at random. Over many throws against a fixed opponent the problem changes. Any opponent that is not perfectly random can be modelled and beaten, and it is trying to do the same to you.

[Lanctot et al. (2023)](https://arxiv.org/abs/2303.03196) turn this into a benchmark for multiagent learning. A match is 1,000 throws, scored +1 for a win, 0 for a tie and -1 for a loss. An agent is evaluated against a population of 43 bots entered in RoShamBo programming tournaments, which range from "always play rock" to strong opponent-modelling programs. The main metric is *population return*: the agent's average match score across the 43 bots. The paper shows that RL, online learning and language model agents can learn good counter-strategies, but still lose to the top bots.

The bots and the game are available in [OpenSpiel](https://github.com/google-deepmind/open_spiel), which this project uses.

## Method

Fictitious play models the opponent by counting: record how often it has played each action in each state, treat those frequencies as its strategy, and play the best response.

A repeated matrix game has no state of its own, so the state has to be chosen. Following the paper's notion of *recall*, a state here is a window of recent moves. The agent keeps three fictitious-play models, each with a different window:

| Model | State |
|---|---|
| 1 | both players' last two moves |
| 2 | the opponent's last two moves |
| 3 | the opponent's last four moves |

Each throw:

1. Every model updates its counts with the opponent's latest move.
2. Every model proposes the best response to its counts for the current state.
3. The agent plays the proposal of the model whose proposals would have earned the most so far.
4. If every model would be behind, the agent plays uniformly at random instead. This is the minmax strategy of the stage game, so it cannot lose in expectation.

Nothing is trained in advance. All learning happens within the match, and a move takes under a millisecond.

## Results

Each configuration plays 10 matches against each of the 43 bots.

| Configuration | Population return | Worst bot | Rank among 44 |
|---|---|---|---|
| **Three models, random fallback** | **224.2** | -41.9 | 4 |
| One model (both players' last two moves) | 210.5 | -28.4 | 5 |
| Three models, no random fallback | 214.2 | -209.0 | 4 |
| Eight models (windows of 1 to 5) | 228.1 | -46.7 | 4 |

- **Several windows help a little.** Three models score about 14 points more than one. Eight models add about 4 more, which is small next to the differences between bots.
- **The random fallback mostly limits losses.** Without it the worst result falls from -42 to -209, against greenberg.

The rank comes from a round robin: every pair of bots plays 10 matches, the agent is added, and all 44 players are ranked by average score against the other 43.

| Rank | Player | Average return |
|---|---|---|
| 1 | greenberg | 290.3 |
| 2 | iocainebot | 253.3 |
| 3 | phasenbott | 233.3 |
| 4 | **this agent** | **224.2** |
| 5 | halbot | 211.9 |
| 6 | mod1bot | 205.8 |
| 7 | biopic | 197.9 |

Against individual bots the agent is near the maximum of 1,000 against simple ones (rockbot 995, rotatebot 992, copybot 977) and slightly negative against the strongest (greenberg -33, iocainebot -21, halbot -42). It loses to 11 of the 43, never by more than 42 points on average.

As a robustness check, the agent was also ranked inside 50,000 random groups of nine bots (excluding greenberg and iocainebot). It finished in the top three of ten in 99.4% of groups and first in 66.8%.

Per-bot returns, the full cross table and the ranking are in [`results/`](results).

## Limitations

- **Exploitability is not measured.** The paper's second metric is how much a best-responding adversary can win from an agent. The agent's best responses are deterministic given its counts, so it is exploitable in principle. The random fallback only starts after it has fallen behind.
- **It does not beat the strongest bots.** It loses slightly to greenberg, iocainebot, phasenbott and halbot.
- **Some patterned bots are learned poorly.** It scores only +23 against debruijn81, far below what it gets from other simple bots.
- **Small samples.** Ten matches per pairing leave a few points of noise in every number above.
- **It assumes it is player 0.**

## Reproducing

```
pip install open_spiel
python evaluate.py      # agent against the 43 bots -> results/agent_returns.json
python tournament.py    # round robin and ranking   -> results/ranking.json
```

`tournament.py` reuses `results/cross_table.json` if it exists; delete it to replay the bot-vs-bot matches. Ablations:

```
python evaluate.py --states "2,2" --out results/ablation_single_state.json
python evaluate.py --no-fallback --out results/ablation_no_fallback.json
python evaluate.py --states "1,1;2,2;3,3;1,0;2,0;3,0;4,0;5,0" --out results/ablation_eight_states.json
```

Runs are seeded (`--seed`, default 0). A different seed changes the numbers slightly.

## References

- M. Lanctot, J. Schultz, N. Burch, M. O. Smith, D. Hennes, T. Anthony, J. Perolat. [Population-based Evaluation in Repeated Rock-Paper-Scissors as a Benchmark for Multiagent Reinforcement Learning](https://arxiv.org/abs/2303.03196). Transactions on Machine Learning Research, 2023.
- [OpenSpiel](https://github.com/google-deepmind/open_spiel): the game, the 43 bots and the RL environment.
