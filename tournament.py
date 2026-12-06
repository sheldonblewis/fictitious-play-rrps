"""Rank the agent among the 43 RRPS bots.

Step 1 plays every pair of bots against each other and saves the cross table.
Step 2 adds the agent's returns (from evaluate.py) and ranks all 44 players by
average return against the other 43. It also samples random groups of nine bots
(excluding iocainebot and greenberg) and ranks the agent within each group of ten.
"""

import argparse
import itertools
import json
import os

import numpy as np
import pyspiel


def cross_table(names, episodes):
  game = pyspiel.load_game(
      f"repeated_game(stage_game=matrix_rps(),num_repetitions={pyspiel.ROSHAMBO_NUM_THROWS},recall=1)")
  table = np.zeros((len(names), len(names)))
  for i, j in itertools.combinations(range(len(names)), 2):
    total = 0.0
    for _ in range(episodes):
      bot0 = pyspiel.make_roshambo_bot(0, names[i])
      bot1 = pyspiel.make_roshambo_bot(1, names[j])
      state = game.new_initial_state()
      while not state.is_terminal():
        state.apply_actions([bot0.step(state), bot1.step(state)])
      total += state.returns()[0]
    table[i, j] = total / episodes
    table[j, i] = -total / episodes
  return table


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--episodes", type=int, default=10)
  parser.add_argument("--agent", default="results/agent_returns.json")
  parser.add_argument("--samples", type=int, default=50000)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", default="results/ranking.json")
  args = parser.parse_args()

  names = sorted(pyspiel.roshambo_bot_names())
  path = "results/cross_table.json"
  if os.path.exists(path):
    table = np.array(json.load(open(path))["table"])
  else:
    table = cross_table(names, args.episodes)
    json.dump({"names": names, "episodes_per_pair": args.episodes, "table": table.round(2).tolist()},
              open(path, "w"))

  agent = json.load(open(args.agent))
  me = np.array([agent["returns"][name] for name in names])

  # All 44 players, ranked by average return against the other 43.
  full = np.vstack([np.hstack([table, -me[:, None]]), np.append(me, 0.0)])
  scores = full.sum(axis=1) / len(names)
  order = np.argsort(-scores)
  players = names + ["this agent"]
  leaderboard = [{"player": players[i], "return": round(float(scores[i]), 1)} for i in order]
  rank = int(np.where(order == len(names))[0][0]) + 1
  for row in leaderboard[:12]:
    print(f"{row['player']:18s} {row['return']:8.1f}")
  print(f"rank among 44: {rank}")

  # Random groups of nine bots plus the agent.
  rng = np.random.default_rng(args.seed)
  pool = [i for i, name in enumerate(names) if name not in ("iocainebot", "greenberg")]
  ranks = np.empty(args.samples, dtype=int)
  for k in range(args.samples):
    idx = rng.choice(pool, 9, replace=False)
    bots = table[np.ix_(idx, idx)].sum(axis=1) - me[idx]
    ranks[k] = int((bots > me[idx].sum()).sum()) + 1
  print(f"top 3 of 10 in {100 * (ranks <= 3).mean():.1f}% of {args.samples} random groups; worst rank {ranks.max()}")

  json.dump({
      "rank_among_44": rank,
      "leaderboard": leaderboard,
      "random_groups_of_nine": {
          "samples": args.samples,
          "top3_fraction": float((ranks <= 3).mean()),
          "first_fraction": float((ranks == 1).mean()),
          "worst_rank": int(ranks.max()),
      },
  }, open(args.out, "w"), indent=2)


if __name__ == "__main__":
  main()
