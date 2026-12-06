"""Play the agent against each of the 43 RRPS bots and save its average return per bot."""

import argparse
import json
import time

import numpy as np
import pyspiel

from open_spiel.python import rl_environment

from agent import DEFAULT_STATES, FictitiousPlayAgent


def play_episode(env, agent, bot):
  bot.restart()
  time_step = env.reset()
  total = 0.0
  while not time_step.last():
    _, state = pyspiel.deserialize_game_and_state(time_step.observations["serialized_state"])
    time_step = env.step([agent.step(time_step).action, bot.step(state)])
    total += time_step.rewards[0]
  return total


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--episodes", type=int, default=10)
  parser.add_argument("--states", default=";".join(f"{a},{b}" for a, b in DEFAULT_STATES),
                      help='state definitions as "a,b;a,b;...", e.g. "2,2;2,0;4,0"')
  parser.add_argument("--no-fallback", action="store_true")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--out", default="results/agent_returns.json")
  args = parser.parse_args()

  np.random.seed(args.seed)
  states = [tuple(int(x) for x in s.split(",")) for s in args.states.split(";")]
  env = rl_environment.Environment(
      f"repeated_game(stage_game=matrix_rps(),num_repetitions={pyspiel.ROSHAMBO_NUM_THROWS},recall=1)",
      include_full_state=True)
  agent = FictitiousPlayAgent(states=states, fallback=not args.no_fallback)

  returns = {}
  start = time.time()
  for name in sorted(pyspiel.roshambo_bot_names()):
    bot = pyspiel.make_roshambo_bot(1, name)
    episodes = [play_episode(env, agent, bot) for _ in range(args.episodes)]
    returns[name] = float(np.mean(episodes))
    print(f"{name:18s} {returns[name]:8.1f}", flush=True)

  moves = len(returns) * args.episodes * pyspiel.ROSHAMBO_NUM_THROWS
  result = {
      "states": states,
      "fallback": not args.no_fallback,
      "episodes_per_bot": args.episodes,
      "population_return": float(np.mean(list(returns.values()))),
      "worst_return": float(min(returns.values())),
      "seconds_per_move": (time.time() - start) / moves,
      "returns": returns,
  }
  print(f"population return {result['population_return']:.1f}, worst {result['worst_return']:.1f}")
  with open(args.out, "w") as f:
    json.dump(result, f, indent=2)


if __name__ == "__main__":
  main()
