# Fictitious play in repeated Rock-Paper-Scissors

A fictitious-play agent for the repeated Rock-Paper-Scissors benchmark of [Lanctot et al. (2023)](https://arxiv.org/abs/2303.03196): 1,000-throw matches against 43 tournament bots. It averages **+224 per match** and ranks **4th of 44** alongside the bots, behind greenberg, iocainebot and phasenbott.

## Method

- Three fictitious-play models count the opponent's moves after each state: both players' last two moves, the opponent's last two, and the opponent's last four.
- Each model proposes the best response to its counts. The agent plays the proposal of the model that has earned the most so far.
- If every model is losing, it plays uniformly at random.

Nothing is trained in advance, and a move takes under a millisecond.

## Results

10 matches against each bot. Rank is by average return in a round robin of all 44 players.

| Configuration | Average return | Worst bot | Rank |
|---|---|---|---|
| **Three models, random fallback** | **224.2** | -41.9 | 4 |
| One model | 210.5 | -28.4 | 5 |
| Three models, no fallback | 214.2 | -209.0 | 4 |
| Eight models | 228.1 | -46.7 | 4 |

It scores about +990 against the simplest bots and loses slightly to the strongest (greenberg -33, halbot -42). Exploitability, the paper's second metric, is not measured.

## Run

```
pip install open_spiel
python evaluate.py      # agent vs the 43 bots
python tournament.py    # round robin and ranking
```

Outputs are in [`results/`](results). The bots and game come from [OpenSpiel](https://github.com/google-deepmind/open_spiel).
