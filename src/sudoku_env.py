import gymnasium as gym
import numpy as np
from gymnasium import spaces


class SudokuEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, quizzes, solutions, blanks=(1, 5), max_steps_factor=3,
                 r_correct=1.0, r_wrong=-1.0, r_invalid=-1.0, r_solved=5.0):
        super().__init__()
        self.quizzes = np.asarray(quizzes, dtype=np.int8).reshape(-1, 9, 9)
        self.solutions = np.asarray(solutions, dtype=np.int8).reshape(-1, 9, 9)
        assert len(self.quizzes) == len(self.solutions)

        self.max_steps_factor = max_steps_factor
        self.r_correct, self.r_wrong = r_correct, r_wrong
        self.r_invalid, self.r_solved = r_invalid, r_solved

        self.action_space = spaces.Discrete(729)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(1539,), dtype=np.float32)

        self._digits = np.arange(1, 10, dtype=np.int8)
        self.set_blanks(blanks)

    # ---- difficulty control (used for curriculum learning) ----
    def set_blanks(self, blanks):
        lo, hi = (blanks, blanks) if np.isscalar(blanks) else blanks
        assert 1 <= lo <= hi, "blanks must satisfy 1 <= low <= high"
        self.blanks_range = (int(lo), int(hi))

    # ---- gymnasium API ----
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if options and "blanks" in options:
            self.set_blanks(options["blanks"])

        idx = int(self.np_random.integers(len(self.quizzes)))
        grid, solution = self.quizzes[idx].copy(), self.solutions[idx]

        # reveal part of the solution so the puzzle has exactly `target` blanks left
        empty = np.argwhere(grid == 0)
        lo, hi = self.blanks_range
        target = min(int(self.np_random.integers(lo, hi + 1)), len(empty))
        n_reveal = len(empty) - target
        if n_reveal > 0:
            pick = self.np_random.choice(len(empty), size=n_reveal, replace=False)
            rows, cols = empty[pick].T
            grid[rows, cols] = solution[rows, cols]

        self.grid, self.solution = grid, solution
        self.given = grid != 0
        self.blanks_left = target
        self.max_steps = self.max_steps_factor * target
        self.steps, self.n_invalid = 0, 0
        self._refresh()
        return self._obs, self._info("start", False)

    def step(self, action):
        self.steps += 1
        cell, d = divmod(int(action), 9)
        row, col = divmod(cell, 9)
        digit = d + 1

        terminated = success = False
        if not self._mask[action]:
            outcome, reward = "invalid", self.r_invalid
            self.n_invalid += 1
        elif self.solution[row, col] == digit:
            outcome, reward = "correct", self.r_correct
            self.grid[row, col] = digit
            self.blanks_left -= 1
            if self.blanks_left == 0:
                reward += self.r_solved
                terminated = success = True
            self._refresh()
        else:
            outcome, reward = "wrong", self.r_wrong
            terminated = True

        truncated = (not terminated) and self.steps >= self.max_steps
        return self._obs, float(reward), terminated, truncated, self._info(outcome, success)

    def action_masks(self):
        return self._mask.copy()

    # ---- internals ----
    def _refresh(self):
        g = self.grid
        onehot = g[..., None] == self._digits                    # [row, col, digit]
        row_has = onehot.any(axis=1)                             # [row, digit]
        col_has = onehot.any(axis=0)                             # [col, digit]
        box_has = onehot.reshape(3, 3, 3, 3, 9).any(axis=(1, 3))  # [box_row, box_col, digit]
        box_has = box_has.repeat(3, axis=0).repeat(3, axis=1)    # back to [row, col, digit]

        free = (g == 0)[..., None] & ~row_has[:, None, :] & ~col_has[None, :, :] & ~box_has
        self._mask = free.reshape(729)

        planes = np.concatenate([(g == 0)[None], onehot.transpose(2, 0, 1)], axis=0)
        self._obs = np.concatenate([planes.reshape(-1), self._mask]).astype(np.float32)

    def _info(self, outcome, success):
        return {"outcome": outcome, "is_success": bool(success),
                "blanks_left": int(self.blanks_left), "n_invalid": int(self.n_invalid)}