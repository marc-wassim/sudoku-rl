import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TINT = {"correct": "tab:green", "wrong": "tab:red", "invalid": "tab:orange"}


def locate(filename):
    # looks in the working dir first, then in every attached Kaggle input
    for pattern in (f"./{filename}", f"./**/{filename}", f"/kaggle/working/{filename}", f"/kaggle/input/**/{filename}"):
        hits = glob.glob(pattern, recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{filename} not found. Attach the output of notebook 1 as an input.")


def load_splits():
    d = np.load(locate("sudoku_data.npz"))
    return d["train_q"], d["train_s"], d["test_q"], d["test_s"]


def draw_board(ax, grid, given, move=None, outcome=None, title=""):
    ax.set_xlim(0, 9); ax.set_ylim(9, 0); ax.set_aspect("equal"); ax.axis("off")
    if move is not None and outcome in TINT:
        ax.add_patch(plt.Rectangle((move[1], move[0]), 1, 1, color=TINT[outcome], alpha=0.45))
    for i in range(10):
        lw = 2.4 if i % 3 == 0 else 0.6
        ax.plot([0, 9], [i, i], color="black", lw=lw)
        ax.plot([i, i], [0, 9], color="black", lw=lw)
    for r in range(9):
        for c in range(9):
            v = int(grid[r, c])
            if v:
                ax.text(c + 0.5, r + 0.55, str(v), ha="center", va="center", fontsize=13,
                        color="black" if given[r, c] else "tab:blue",
                        fontweight="bold" if given[r, c] else "normal")
    ax.set_title(title, fontsize=9)


def make_random_policy(masked, seed=0):
    rng = np.random.default_rng(seed)

    def policy(env, obs):
        if masked:
            return int(rng.choice(np.flatnonzero(env.action_masks())))
        return int(rng.integers(env.action_space.n))

    return policy


def play_episode(env, policy, blanks, seed):
    obs, info = env.reset(seed=seed, options={"blanks": blanks})
    given = env.given.copy()
    frames = [dict(grid=env.grid.copy(), move=None, outcome="start")]
    done = False
    while not done:
        action = policy(env, obs)
        row, col = divmod(action // 9, 9)
        obs, reward, term, trunc, info = env.step(action)
        frames.append(dict(grid=env.grid.copy(), move=(row, col), outcome=info["outcome"]))
        done = term or trunc
    return given, frames, info


def show_frames(given, frames, title, n_show=6):
    idx = np.unique(np.linspace(0, len(frames) - 1, min(n_show, len(frames))).astype(int))
    fig, axes = plt.subplots(1, len(idx), figsize=(3.2 * len(idx), 3.6))
    for ax, i in zip(np.atleast_1d(axes), idx):
        f = frames[i]
        draw_board(ax, f["grid"], given, f["move"], f["outcome"], f"step {i} | {f['outcome']}")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    plt.show()


def evaluate_policy(env, policy, n_episodes, blanks, seed=0):
    rows = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed if ep == 0 else None, options={"blanks": blanks})
        total, done = 0.0, False
        while not done:
            obs, reward, term, trunc, info = env.step(policy(env, obs))
            total += reward
            done = term or trunc
        rows.append(dict(blanks=blanks, success=info["is_success"], reward=total,
                         steps=env.steps, invalid=info["n_invalid"]))
    return pd.DataFrame(rows)