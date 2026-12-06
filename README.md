# Opponent-modelling agent for repeated Rock-Paper-Scissors

An online-learning agent for Google DeepMind's multi-agent RL benchmark, repeated Rock-Paper-Scissors ([Lanctot et al., 2023](https://arxiv.org/abs/2303.03196)). It averages **+224 per 1,000-throw match** against the 43 tournament bots and ranks **4th of 44**.

- **Opponent modelling:** an ensemble of three fictitious-play models, each conditioning on a different history window.
- **Model selection:** the agent best-responds with whichever model is currently most profitable.
- **Game-theoretic fallback:** it switches to the minimax (uniform random) strategy when every model is losing.
- **No pre-training:** all learning happens in-match, in under 1 ms per move.

| Agent | Avg return | Worst bot | Rank |
|---|---|---|---|
| **Ensemble + fallback** | **224.2** | -41.9 | 4 |
| Single model | 210.5 | -28.4 | 5 |
| Ensemble, no fallback | 214.2 | -209.0 | 4 |

```
pip install open_spiel
python evaluate.py && python tournament.py
```

Built on [OpenSpiel](https://github.com/google-deepmind/open_spiel). Results are in [`results/`](results).
