# Opponent-modelling agent for repeated Rock-Paper-Scissors

An online-learning agent that learns to read and exploit its opponent mid-match, with no pre-training.

It plays Google DeepMind's multi-agent RL benchmark from [Lanctot et al. (2023)](https://arxiv.org/abs/2303.03196): 1,000-throw matches of Rock-Paper-Scissors against 43 tournament bots, a population that the paper's RL and LLM agents could not top.

**Results:** +224 average return per match, **4th of 44** in a round robin with the bots, at under 1 ms per move.

```
pip install open_spiel
python evaluate.py && python tournament.py
```

Built on [OpenSpiel](https://github.com/google-deepmind/open_spiel). Full results are in [`results/`](results).
