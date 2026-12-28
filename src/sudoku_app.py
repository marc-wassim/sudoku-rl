import glob
import html
import time
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from sb3_contrib import MaskablePPO
from stable_baselines3 import A2C

from sudoku_agents import N_BOARD, MaskedDQN
from sudoku_env import SudokuEnv
from sudoku_solvers import givens_conflict, solve
from sudoku_utils import load_splits

AUTHOR_LINE = "Marc Wassim, ID 320230095. Teaching assistant: Eng. Zeina Ahmed. Supervisor: Dr. Ahmed Bayomi."
CLASSES = {"PPO": MaskablePPO, "A2C": A2C, "DQN": MaskedDQN}
ROOTS = [".", "/kaggle/input", "/kaggle/working"]
SPEEDS = {"Slow": 0.6, "Normal": 0.25, "Fast": 0.08, "Instant": 0.0}

THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="violet", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"])

CSS = """
.gradio-container {max-width: 1280px !important; margin: auto;}
.hero {background: linear-gradient(135deg, #1e1b4b 0%, #312e81 48%, #0e7490 100%); border-radius: 20px;
       padding: 30px 34px; position: relative; overflow: hidden; box-shadow: 0 10px 30px rgba(49,46,129,.25);}
.hero::after {content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px; border-radius: 50%;
       background: radial-gradient(circle, rgba(255,255,255,.18), rgba(255,255,255,0) 70%);}
.hero h1 {font-size: 2.1rem; font-weight: 800; letter-spacing: -.02em; margin: 0 0 6px 0; color: #fff !important;}
.hero p {margin: 0; max-width: 64ch; color: #c7d2fe !important; font-size: 1.02rem; line-height: 1.5;}
.hero .chips {margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap;}
.hero .chips span {background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.22); color: #e0e7ff;
       padding: 4px 12px; border-radius: 999px; font-size: .82rem; font-weight: 600;}
.hero .stats {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin-top: 20px;}
.hero .stat {background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.18); border-radius: 14px; padding: 12px 16px;}
.hero .stat b {display: block; font-size: 1.55rem; color: #fff !important; line-height: 1.2;}
.hero .stat small {color: #c7d2fe !important; font-size: .8rem;}
.card {background: var(--background-fill-primary); border: 1px solid var(--border-color-primary); border-radius: 16px;
       padding: 16px; box-shadow: 0 1px 3px rgba(15,23,42,.06);}
.section-title {font-weight: 700; font-size: .78rem; letter-spacing: .08em; text-transform: uppercase;
       color: var(--body-text-color-subdued); margin: 0 0 6px 2px;}
.board-wrap {max-width: 540px; margin: 0 auto;}
.board-title {display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; font-weight: 700;}
.sdk {display: grid; grid-template-columns: repeat(9, 1fr); aspect-ratio: 1 / 1; border: 3px solid #0f172a; border-radius: 12px;
      overflow: hidden; background: #ffffff; box-shadow: 0 6px 18px rgba(15,23,42,.14);}
.sdk .c {display: flex; align-items: center; justify-content: center; font-size: clamp(16px, 2.6vw, 28px);
      border-right: 1px solid #cbd5e1; border-bottom: 1px solid #cbd5e1; color: #0f172a; min-height: 0;}
.sdk .c.br {border-right: 2px solid #0f172a;} .sdk .c.bb {border-bottom: 2px solid #0f172a;}
.sdk .c.cr {border-right: none;} .sdk .c.cb {border-bottom: none;}
.sdk .g {font-weight: 800; background: #f1f5f9; color: #0f172a;}
.sdk .a {font-weight: 600; color: #4338ca; background: #eef2ff;}
.sdk .e {background: #ffffff;}
.sdk .ok {background: #bbf7d0 !important; color: #14532d !important; animation: pop .4s ease;}
.sdk .no {background: #fecaca !important; color: #991b1b !important; animation: shake .45s ease;}
.sdk .hn {background: #fde68a !important; color: #78350f !important; box-shadow: inset 0 0 0 3px #f59e0b;}
@keyframes pop {0% {transform: scale(.6);} 60% {transform: scale(1.12);} 100% {transform: scale(1);}}
@keyframes shake {0%,100% {transform: translateX(0);} 25% {transform: translateX(-4px);} 75% {transform: translateX(4px);}}
.badge {display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: .8rem; font-weight: 700;}
.badge.idle {background: #e2e8f0; color: #334155;} .badge.play {background: #e0e7ff; color: #3730a3;}
.badge.win {background: #dcfce7; color: #166534;} .badge.lose {background: #fee2e2; color: #991b1b;}
.tiles {display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 6px 0 12px 0;}
.tile {background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary); border-radius: 12px;
       padding: 10px 6px; text-align: center;}
.tile b {display: block; font-size: 1.3rem;} .tile small {color: var(--body-text-color-subdued); font-size: .74rem;}
.log {max-height: 300px; overflow: auto; font-size: .88rem; display: flex; flex-direction: column; gap: 4px;}
.log div {padding: 5px 10px; border-left: 4px solid #94a3b8; background: var(--background-fill-secondary); border-radius: 6px;}
.log .ok {border-color: #22c55e;} .log .no {border-color: #ef4444;} .log .info {border-color: #6366f1;}
.msg {padding: 12px 16px; border-radius: 12px; background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary);}
.msg.good {background: #f0fdf4; border-color: #86efac; color: #14532d;}
.msg.bad {background: #fef2f2; border-color: #fca5a5; color: #7f1d1d;}
.msg.warn {background: #fffbeb; border-color: #fcd34d; color: #78350f;}
.algos {display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px;}
.algos .card h3 {margin: 0 0 6px 0;}
.footer {text-align: center; color: var(--body-text-color-subdued); font-size: .85rem; padding: 14px 0 4px 0;
       border-top: 1px solid var(--border-color-primary); margin-top: 18px;}
button.primary {font-weight: 700 !important;}
"""


def find_all(pattern):
    hits = []
    for root in ROOTS:
        hits += glob.glob(f"{root}/**/{pattern}", recursive=True)
    return sorted(set(hits))


def load_models():
    models = {}
    for algo, cls in CLASSES.items():
        paths = find_all(f"{algo}_s*.zip")
        paths.sort(key=lambda p: ("_s42" not in p, p))          # seed 42 first
        if paths:
            models[algo] = cls.load(paths[0], device="cpu")
    if not models:
        raise FileNotFoundError("No trained models found. Attach the output of notebook 2.")
    return models


def act(model, obs):
    batch = np.atleast_2d(obs)
    extra = {"action_masks": batch[:, N_BOARD:].astype(bool)} if isinstance(model, MaskablePPO) else {}
    return int(np.asarray(model.predict(batch, deterministic=True, **extra)[0]).reshape(-1)[0])


# ----------------------------- rendering -----------------------------
def board_html(grid, given, move=None, outcome=None, caption=""):
    grid, given = np.asarray(grid).reshape(81), np.asarray(given).reshape(81)
    mark = {"correct": "ok", "wrong": "no", "invalid": "no", "hint": "hn"}.get(outcome, "")
    cells = []
    for i in range(81):
        r, c = divmod(i, 9)
        cls = ["c", "g" if given[i] else ("a" if grid[i] else "e")]
        if c % 3 == 2 and c < 8:
            cls.append("br")
        if r % 3 == 2 and r < 8:
            cls.append("bb")
        if c == 8:
            cls.append("cr")
        if r == 8:
            cls.append("cb")
        if move is not None and mark and (r, c) == tuple(move):
            cls.append(mark)
        cells.append(f'<div class="{" ".join(cls)}">{int(grid[i]) if grid[i] else ""}</div>')
    head = f'<div class="board-title"><span>{html.escape(caption)}</span></div>' if caption else ""
    return f'<div class="board-wrap">{head}<div class="sdk">{"".join(cells)}</div></div>'


def message(text, kind=""):
    return f'<div class="msg {kind}">{text}</div>'


def panel_html(p, name):
    badge = {"idle": ("Ready", "idle"), "play": ("Playing", "play"), "win": ("Solved", "win"), "lose": ("Stopped", "lose")}[p.state]
    left = int((p.env.grid == 0).sum())
    return (f'<div class="section-title">{html.escape(name)} <span class="badge {badge[1]}">{badge[0]}</span></div>'
            f'<div class="tiles"><div class="tile"><b>{p.moves}</b><small>moves</small></div>'
            f'<div class="tile"><b>{p.correct}</b><small>correct</small></div>'
            f'<div class="tile"><b>{left}</b><small>empty left</small></div>'
            f'<div class="tile"><b>{p.seconds:.1f}s</b><small>elapsed</small></div></div>')


def log_html(p):
    if not p.log:
        return '<div class="log"><div class="info">No moves yet.</div></div>'
    rows = "".join(f'<div class="{k}">{html.escape(t)}</div>' for k, t in reversed(p.log[-14:]))
    return f'<div class="log">{rows}</div>'


# ----------------------------- game logic -----------------------------
def make_env(grid, solution):
    env = SudokuEnv(np.asarray(grid).reshape(1, 81), np.asarray(solution).reshape(1, 81))
    obs, _ = env.reset(seed=0, options={"blanks": 81})            # 81 keeps the puzzle exactly as given
    return env, obs


class Player:
    def __init__(self, policy, grid, solution):
        self.env, self.obs = make_env(grid, solution)
        self.given, self.policy = self.env.given.copy(), policy
        self.moves = self.correct = 0
        self.log, self.last, self.state, self.seconds = [], None, "idle", 0.0
        self.done = False

    def step(self):
        t0 = time.perf_counter()
        self.state = "play"
        action = self.policy(self.obs)
        row, col, digit = action // 81, action // 9 % 9, action % 9 + 1
        self.obs, _, term, trunc, info = self.env.step(action)
        self.moves += 1
        self.done = term or trunc
        self.last = ((row, col), info["outcome"])
        self.correct += info["outcome"] == "correct"
        kind = {"correct": "ok", "wrong": "no", "invalid": "no"}[info["outcome"]]
        self.log.append((kind, f"{self.moves}. {digit} at row {row + 1}, col {col + 1} ({info['outcome']})"))
        if self.done:
            self.state = "win" if info["is_success"] else "lose"
        self.seconds += time.perf_counter() - t0

    def board(self, caption):
        move, outcome = self.last if self.last else (None, None)
        return board_html(self.env.grid, self.given, move, outcome, caption)


def table_to_grid(table):
    arr = pd.DataFrame(table).apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
    if arr.shape != (9, 9) or ((arr < 0) | (arr > 9) | (arr != np.round(arr))).any():
        raise ValueError("Use whole numbers from 0 to 9 in a 9x9 grid (0 = empty).")
    return arr.astype(int).reshape(81)


def check_puzzle(flat):
    if givens_conflict(flat):
        return None, "Two equal digits share a row, column or box."
    found, _ = solve(flat, limit=2)
    if not found:
        return None, "This puzzle has no solution."
    if len(found) > 1:
        return None, "This puzzle has more than one solution. Add more clues."
    return np.array(found[0]), "ok"


def headline_stats(n_models):
    stats = [(str(n_models), "algorithms compared"), ("729", "possible moves per step")]
    for path in find_all("evaluation_table.csv")[:1]:
        t = pd.read_csv(path)
        row = t[(t["algorithm"] == "PPO") & (t["blanks"] == t["blanks"].max())]
        if len(row):
            stats.insert(0, (f"{100 * float(row['success'].iloc[0]):.0f}%", "held-out puzzles solved (PPO)"))
    for path in find_all("training_cost.csv")[:1]:
        t = pd.read_csv(path)
        if "parameters" in t and len(t):
            stats.append((f"{int(t['parameters'].min()):,}", "parameters in the smallest agent"))
    return stats


def build(models=None):
    models = models or load_models()
    algos = list(models)
    train_q, train_s, test_q, test_s = load_splits()
    pool = SudokuEnv(test_q, test_s)
    rng = np.random.default_rng(0)

    def agent_policy(name):
        return lambda obs: act(models[name], obs)

    def random_policy(obs):
        return int(rng.choice(np.flatnonzero(obs[N_BOARD:])))

    def sample_puzzle(blanks, seed):
        target = int(blanks)
        pool.reset(seed=int(seed), options={"blanks": target})
        grid, solution = pool.grid.reshape(81).copy(), pool.solution.reshape(81).copy()
        if target > int((grid == 0).sum()):       # dataset puzzles have ~47 blanks: remove clues, keep the solution unique
            gen = np.random.default_rng(int(seed))
            for cell in gen.permutation(np.flatnonzero(grid)):
                if int((grid == 0).sum()) >= target:
                    break
                value, grid[cell] = grid[cell], 0
                if len(solve(grid, limit=2)[0]) != 1:
                    grid[cell] = value
        return grid, solution

    # ---------- tab 1 ----------
    def new_puzzle(blanks, seed):
        grid, solution = sample_puzzle(blanks, seed)
        n = int((grid == 0).sum())
        note = "" if n >= int(blanks) else f" (asked for {int(blanks)}: no more clues could be removed with a unique solution)"
        idle = Player(agent_policy(algos[0]), grid, solution)
        blank = board_html(grid, grid > 0, caption="Random player")
        return (board_html(grid, grid > 0, caption="Agent"), blank, {"grid": grid, "solution": solution},
                message(f"Puzzle ready with <b>{n}</b> empty cells{note}. Press <b>Watch</b>."),
                panel_html(idle, "Agent"), panel_html(idle, "Random player"), log_html(idle))

    def watch(state, algo, speed, race):
        if not state:
            yield (None, None, message("Press <b>New puzzle</b> first.", "warn"), "", "", "")
            return
        delay = SPEEDS[speed]
        agent = Player(agent_policy(algo), state["grid"], state["solution"])
        rival = Player(random_policy, state["grid"], state["solution"])
        while not (agent.done and (rival.done or not race)):
            if not agent.done:
                agent.step()
            if race and not rival.done:
                rival.step()
            yield (agent.board(f"{algo} agent"), rival.board("Random player") if race else gr.skip(),
                   message("Playing..."), panel_html(agent, f"{algo} agent"),
                   panel_html(rival, "Random player") if race else gr.skip(), log_html(agent))
            if delay and not (agent.done and (rival.done or not race)):
                time.sleep(delay)
        win = agent.state == "win"
        text = (f"<b>Solved</b> in {agent.moves} moves, every move correct." if win else
                f"<b>Stopped</b> after {agent.moves} moves: the agent placed a wrong digit (shown in red).")
        if race:
            text += f" The random player {'also solved it' if rival.state == 'win' else 'failed'} ({rival.moves} moves)."
        yield (agent.board(f"{algo} agent"), rival.board("Random player") if race else gr.skip(),
               message(text, "good" if win else "bad"), panel_html(agent, f"{algo} agent"),
               panel_html(rival, "Random player") if race else gr.skip(), log_html(agent))

    # ---------- tab 2 ----------
    def random_table(blanks, seed):
        grid, _ = sample_puzzle(blanks, seed)
        return pd.DataFrame(grid.reshape(9, 9))

    def string_to_table(text):
        digits = "".join(ch for ch in str(text) if ch.isdigit() or ch == ".").replace(".", "0")
        if len(digits) != 81:
            return gr.skip(), message("Paste exactly 81 characters (digits, with 0 or . for empty).", "warn")
        return pd.DataFrame(np.array([int(d) for d in digits]).reshape(9, 9)), message("Puzzle loaded. Press <b>Check puzzle</b>.")

    def prepared(table):
        try:
            flat = table_to_grid(table)
        except ValueError as e:
            return None, None, message(str(e), "warn")
        solution, msg = check_puzzle(flat)
        if solution is None:
            return flat, None, message(msg, "bad")
        return flat, solution, None

    def check(table):
        flat, solution, err = prepared(table)
        if flat is None:
            return None, err
        if solution is None:
            return board_html(flat, flat > 0, caption="Your puzzle"), err
        return (board_html(flat, flat > 0, caption="Your puzzle"),
                message(f"Valid puzzle with a unique solution and <b>{int((flat == 0).sum())}</b> empty cells.", "good"))

    def hint(table, algo):
        flat, solution, err = prepared(table)
        if flat is None:
            return None, err, None
        if solution is None:
            return board_html(flat, flat > 0, caption="Your puzzle"), err, None
        if not (flat == 0).any():
            return board_html(flat, flat > 0, caption="Complete"), message("The grid is already complete.", "good"), None
        env, obs = make_env(flat, solution)
        action = act(models[algo], obs)
        row, col, digit = action // 81, action // 9 % 9, action % 9 + 1
        good = solution[row * 9 + col] == digit
        shown = flat.copy()
        shown[row * 9 + col] = digit
        text = (f"<b>{algo}</b> suggests <b>{digit}</b> in row {row + 1}, column {col + 1}. "
                + ("This matches the solution." if good else "This differs from the solution: the agent would lose here."))
        return (board_html(shown, flat > 0, (row, col), "hint", "Hint"),
                message(text, "good" if good else "warn"), {"cell": row * 9 + col, "digit": digit})

    def apply_hint(table, hint_state):
        if not hint_state:
            return gr.skip(), message("Ask for a hint first.", "warn")
        flat = table_to_grid(table)
        flat[hint_state["cell"]] = hint_state["digit"]
        return pd.DataFrame(flat.reshape(9, 9)), message("Hint placed on the grid.")

    def solve_table(table, algo, speed):
        flat, solution, err = prepared(table)
        if flat is None:
            yield None, err, ""
            return
        if solution is None:
            yield board_html(flat, flat > 0, caption="Your puzzle"), err, ""
            return
        agent = Player(agent_policy(algo), flat, solution)
        while not agent.done:
            agent.step()
            yield agent.board(f"{algo} agent"), message("Playing..."), panel_html(agent, f"{algo} agent")
            if SPEEDS[speed] and not agent.done:
                time.sleep(SPEEDS[speed])
        t0 = time.perf_counter()
        _, nodes = solve(flat)
        ms = 1000 * (time.perf_counter() - t0)
        win = agent.state == "win"
        text = (f"<b>{algo}</b> {'solved the puzzle' if win else 'stopped after a wrong digit'} in {agent.moves} moves "
                f"({agent.seconds:.2f} s). Backtracking solver: solved in {ms:.1f} ms with {nodes} search nodes.")
        yield agent.board(f"{algo} agent"), message(text, "good" if win else "bad"), panel_html(agent, f"{algo} agent")

    # ---------- results ----------
    figures = [p for p in find_all("*.png") if "/figures/" in p.replace("\\", "/")]
    tables = [("Training cost and stability", "training_cost.csv"), ("Agents against classical solvers", "agents_vs_classical.csv"),
              ("Stress test: success rate by number of clues", "stress_test.csv")]

    stats = "".join(f'<div class="stat"><b>{v}</b><small>{html.escape(l)}</small></div>' for v, l in headline_stats(len(algos)))
    hero = (f'<div class="hero"><h1>Sudoku Reinforcement Learning Lab</h1>'
            f'<p>Deep RL agents that learned to solve Sudoku from rewards alone. Watch them play, race them against a random player, '
            f'type your own puzzle and ask for a hint.</p>'
            f'<div class="chips"><span>DQN</span><span>A2C</span><span>PPO</span><span>Gymnasium</span><span>Stable-Baselines3</span>'
            f'<span>Action masking</span><span>Curriculum learning</span></div><div class="stats">{stats}</div></div>')

    with gr.Blocks(title="Sudoku Reinforcement Learning Lab", fill_width=True) as demo:
        gr.HTML(hero)
        with gr.Tabs():
            with gr.Tab("Watch an agent solve"):
                state = gr.State(None)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=3, min_width=300, elem_classes="card"):
                        gr.HTML('<div class="section-title">Setup</div>')
                        algo1 = gr.Radio(algos, value=algos[0], label="Algorithm")
                        blanks1 = gr.Slider(1, 56, value=40, step=1, label="Empty cells (training puzzles have about 47)")
                        seed1 = gr.Number(value=1, precision=0, label="Puzzle number")
                        speed1 = gr.Radio(list(SPEEDS), value="Normal", label="Speed")
                        race = gr.Checkbox(value=False, label="Race a random player on the same puzzle")
                        new_btn = gr.Button("New puzzle")
                        watch_btn = gr.Button("Watch", variant="primary")
                        status1 = gr.HTML(message("Press <b>New puzzle</b> to begin."))
                    with gr.Column(scale=5, min_width=360):
                        with gr.Row():
                            with gr.Column(elem_classes="card"):
                                board1 = gr.HTML(board_html(np.zeros(81), np.zeros(81), caption="Agent"))
                            with gr.Column(elem_classes="card", visible=False) as rival_col:
                                board1b = gr.HTML(board_html(np.zeros(81), np.zeros(81), caption="Random player"))
                    with gr.Column(scale=3, min_width=280, elem_classes="card"):
                        panel1 = gr.HTML("")
                        panel1b = gr.HTML("")
                        gr.HTML('<div class="section-title">Move log</div>')
                        log1 = gr.HTML("")
                race.change(lambda r: gr.update(visible=r), race, rival_col)
                new_btn.click(new_puzzle, [blanks1, seed1], [board1, board1b, state, status1, panel1, panel1b, log1], api_name="new_puzzle")
                watch_btn.click(watch, [state, algo1, speed1, race], [board1, board1b, status1, panel1, panel1b, log1], api_name="watch")

            with gr.Tab("My own puzzle"):
                hint_state = gr.State(None)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=340, elem_classes="card"):
                        gr.HTML('<div class="section-title">Puzzle (0 = empty)</div>')
                        table = gr.Dataframe(value=pd.DataFrame(np.zeros((9, 9), dtype=int)), headers=[str(i) for i in range(1, 10)],
                                             datatype="number", row_count=(9, "fixed"), col_count=(9, "fixed"),
                                             interactive=True, show_label=False)
                        with gr.Row():
                            blanks2 = gr.Slider(1, 56, value=30, step=1, label="Empty cells")
                            seed2 = gr.Number(value=5, precision=0, label="Puzzle number")
                        load_btn = gr.Button("Load a random puzzle")
                        text2 = gr.Textbox(label="Or paste 81 characters", placeholder="0043002090050090010700600430060020871900074000...", lines=1)
                        paste_btn = gr.Button("Load pasted puzzle")
                    with gr.Column(scale=4, min_width=340):
                        with gr.Column(elem_classes="card"):
                            board2 = gr.HTML(board_html(np.zeros(81), np.zeros(81), caption="Your puzzle"))
                        status2 = gr.HTML(message("Type or load a puzzle, then press <b>Check puzzle</b>."))
                    with gr.Column(scale=3, min_width=280, elem_classes="card"):
                        gr.HTML('<div class="section-title">Agent</div>')
                        algo2 = gr.Radio(algos, value=algos[0], label="Algorithm")
                        speed2 = gr.Radio(list(SPEEDS), value="Fast", label="Speed")
                        check_btn = gr.Button("Check puzzle")
                        hint_btn = gr.Button("Hint")
                        apply_btn = gr.Button("Place the hint")
                        solve_btn = gr.Button("Agent solves it", variant="primary")
                        panel2 = gr.HTML("")
                load_btn.click(random_table, [blanks2, seed2], table, api_name="load_puzzle")
                paste_btn.click(string_to_table, text2, [table, status2], api_name="paste")
                check_btn.click(check, table, [board2, status2], api_name="check")
                hint_btn.click(hint, [table, algo2], [board2, status2, hint_state], api_name="hint")
                apply_btn.click(apply_hint, [table, hint_state], [table, status2], api_name="apply_hint")
                solve_btn.click(solve_table, [table, algo2, speed2], [board2, status2, panel2], api_name="solve")

            with gr.Tab("Results"):
                gr.HTML(message("Figures and tables saved by notebook 3."))
                if figures:
                    gr.Gallery(value=figures, label="Figures", columns=2, height=640, object_fit="contain")
                else:
                    gr.HTML(message("Attach the output of notebook 3 to see the figures here.", "warn"))
                for title, name in tables:
                    hit = find_all(name)[:1]
                    if hit:
                        gr.HTML(f'<div class="section-title" style="margin-top:14px">{title}</div>')
                        gr.Dataframe(value=pd.read_csv(hit[0]), interactive=False)

            with gr.Tab("How it works"):
                gr.HTML(
                    '<div class="algos">'
                    '<div class="card"><h3>The problem</h3><p><b>State:</b> one-hot board plus the map of legal moves.<br>'
                    '<b>Action:</b> place digit <i>d</i> in cell (<i>r</i>, <i>c</i>): 729 actions.<br>'
                    '<b>Reward:</b> +1 correct digit, +5 when solved, -1 for a wrong or illegal move. A wrong digit ends the game.</p></div>'
                    '<div class="card"><h3>DQN</h3><p>Learns the value of every move from a replay buffer of past experience, '
                    'with a slowly updated target network. Off-policy and very sample-efficient.</p></div>'
                    '<div class="card"><h3>A2C</h3><p>A simple actor-critic. The actor raises the probability of moves that did better '
                    'than the critic expected. Cheap per step, but the least stable.</p></div>'
                    '<div class="card"><h3>PPO</h3><p>Actor-critic with clipped updates that keep each new policy close to the old one. '
                    'Stable, and it supports action masking.</p></div>'
                    '<div class="card"><h3>The shared network</h3><p>One small set of weights is reused for all 729 moves. Each move looks at '
                    'the candidates in its own cell, row, column and box. All three algorithms use it with the same legal-move mask.</p></div>'
                    '<div class="card"><h3>Limits</h3><p>The agents never search or undo a move. With very few clues, no move can be deduced and they '
                    'may place a wrong digit, which a backtracking solver never does.</p></div></div>')
        gr.HTML(f'<div class="footer">{html.escape(AUTHOR_LINE)}</div>')
    return demo


def launch(demo=None, **kwargs):
    demo = demo or build()
    return demo.queue().launch(theme=THEME, css=CSS, **kwargs)
