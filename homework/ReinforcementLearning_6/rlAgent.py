from pathlib import Path
import pickle
import numpy as np
import random

StateKey = tuple[int, ...]
Action = tuple[int, int]

# RL training methods
def board_to_state_key(board: np.ndarray) -> StateKey:
    """
    Convert a 3x3 tic-tac-toe board into a hashable state key.

    The board entries are expected to be -1 (O), 0 (empty), or 1 (X).
    The returned key is a length-9 tuple of ints, in row-major order.
    """
    return tuple(int(val) for val in board.ravel())

class RLAgent:
    def __init__(self, symbol: int, eps: float = 0.1, alpha: float = 0.1, gamma: float = 1):
        self.symbol = symbol
        self.eps = eps
        self.alpha = alpha
        self.gamma = gamma # No discount rate for these small games
        self.q: dict[StateKey, dict[Action, float]] = {}
        self._episode: list[tuple[StateKey, Action]] = []

    def update_from_episode(self, reward: float) -> None:
        for state, action in self._episode:
            q_s_a = self.q.setdefault(state, {})
            old = q_s_a.get(action, 0.0)
            q_s_a[action] = old + self.alpha * (reward - old)
        self._episode.clear()

        # If gamma decay was not 1, then something like this could be used
        # G = reward
        # # walk backwards through the episode
        # for state, action in reversed(self._episode):
        #     q_s_a = self.q.setdefault(state, {})
        #     old = q_s_a.get(action, 0.0)
        #     q_s_a[action] = old + self.alpha * (G - old)
        #     G *= self.gamma   # discount for the next (earlier) step
        # self._episode.clear()
    
    @staticmethod
    def _legal_actions(board: np.ndarray) -> list[Action]:
        empty_row_cols =  np.argwhere(board == 0)
        return [(int(r), int(c)) for r, c in empty_row_cols]

    def select_action(self, board: np.ndarray) -> Action:
        state = board_to_state_key(board)
        legal_actions = self._legal_actions(board)

        if state not in self.q:
            self.q[state] = {a: 0.0 for a in legal_actions}
        
        # Explore or Exploit?
        if random.random() < self.eps:
            action = random.choice(legal_actions)
        else:
            q_s_a = self.q[state] # dictionary for state s where each action points to value
            max_val = max(q_s_a[a] for a in legal_actions)
            best_actions = [a for a in legal_actions if q_s_a[a] == max_val]
            action = random.choice(best_actions)
        # Record (state, action) in episode for later
        self._episode.append((state, action))
        return action
    
    def start_episode(self) -> None:
        # Clear list
        self._episode.clear()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.q, f)

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            self.q = pickle.load(f)
    