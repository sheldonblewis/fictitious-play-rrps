"""Fictitious play over several definitions of "state" for repeated Rock-Paper-Scissors."""

import numpy as np
import pyspiel

from open_spiel.python import rl_agent

# Each state is (a, b): the opponent's last `a` moves and our own last `b` moves.
DEFAULT_STATES = ((2, 2), (2, 0), (4, 0))


class FictitiousPlayAgent(rl_agent.AbstractAgent):
  """Plays the best response to the opponent's empirical move frequencies.

  One fictitious-play model is kept per state definition. Each model counts how
  often the opponent played each action after each state it has seen and
  proposes the best response to the counts for the current state. The agent
  plays the proposal of the model that would have earned the most so far. If
  every model would be behind, it plays uniformly at random, which is the
  minmax strategy of the stage game.

  The agent assumes it is player 0 of an environment created with
  include_full_state=True.
  """

  def __init__(self, num_actions=3, states=DEFAULT_STATES, fallback=True, name="fictitious_play"):
    assert num_actions == 3
    self._num_actions = num_actions
    self._states = tuple(states)
    self._fallback = fallback

  def step(self, time_step, is_evaluation=False):
    if time_step.last():
      return
    _, state = pyspiel.deserialize_game_and_state(time_step.observations["serialized_state"])
    history = state.history()  # [mine, theirs, mine, theirs, ...]

    if len(history) == 0:
      self._counts = [{} for _ in self._states]
      self._scores = np.zeros(len(self._states))
    else:
      theirs_last = history[-1]
      for i in range(len(self._states)):
        # Counts start at a random value below 1 so ties are broken randomly.
        self._counts[i].setdefault(self._keys[i], np.random.rand(3))[theirs_last] += 1
      # What each model's proposal would have earned: +1 win, 0 tie, -1 loss.
      self._scores += (self._best - theirs_last + 4) % 3 - 1

    mine, theirs = history[0::2], history[1::2]
    self._keys = [
        (tuple(theirs[max(len(theirs) - a, 0):]), tuple(mine[max(len(mine) - b, 0):]))
        for a, b in self._states
    ]
    counts = [self._counts[i].get(self._keys[i], np.random.rand(3)) for i in range(len(self._states))]
    # Expected payoff of action x is counts[x - 1] - counts[x + 1]: x beats x - 1 and loses to x + 1.
    self._best = np.array([np.argmax(np.roll(c, 1) - np.roll(c, -1)) for c in counts])

    action = int(self._best[np.argmax(self._scores)])
    if self._fallback and self._scores.max() < 0:
      action = int(np.random.randint(3))

    probs = np.zeros(self._num_actions)
    probs[action] = 1.0
    return rl_agent.StepOutput(action=action, probs=probs)
