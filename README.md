## Interactive UI
![UI Screenshot 1](figures/ui1.png)
![UI Screenshot 2](figures/ui2.png)
![UI Screenshot 3](figures/ui3.png)
# Solving Sudoku with Deep Reinforcement Learning

Three deep RL algorithms (**DQN**, **A2C**, **PPO**) learn to solve Sudoku from rewards alone, using a custom
[Gymnasium](https://gymnasium.farama.org/) environment and [Stable-Baselines3](https://stable-baselines3.readthedocs.io/).
The project includes a curriculum, ablations, a stress test, a comparison with classical solvers and an interactive UI.

## Highlights

- Custom `SudokuEnv`: one-hot board and legal-move map as state, 729 discrete actions, action masking.
- Curriculum learning from 5 empty cells up to full puzzles (about 47 empty cells).
- One small constraint-aware network shared by all 729 moves (about 10k parameters), used identically by all three algorithms.
- All three algorithms solve **100%** of held-out puzzles (1,000 test puzzles, 3 seeds each).
- Interactive Gradio app: watch an agent play, race a random player, enter your own puzzle, ask for hints.

## Results

Held-out puzzles from the Kaggle dataset, success rate over 3 seeds:

| Algorithm | Solved (original puzzles) | Steps to 90% | Training time |
|---|---|---|---|
| PPO | 100% | about 3,300 | 7.9 min |
| A2C | 100% | about 9,300 | 3.4 min |
| DQN | 100% | about 4,000 | 14.8 min |

Ablations: a plain fully connected network learns nothing within the same budget (0% on original puzzles, same as random legal play),
and training without the action mask needs about 36,000 steps instead of about 3,000.

**Stress test (fewer clues than any training puzzle, 24 to 30 clues):** the agents solve about 34 to 41%, a rule-based singles solver 62%,
and a backtracking solver 100%. The agents never search or undo a move, so they fail when no move can be deduced directly.
Training on harder puzzles did not improve this in a short test, so it remains a documented limitation.

Full tables and figures are in `results/` and `figures/`.

## Repository layout

```
notebooks/   01 environment and data, 02 training, 03 evaluation, 04 interactive UI (with outputs)
src/         environment, agents, solvers and the Gradio app
data/        train/test split of the Kaggle puzzles (sudoku_data.npz)
models/      trained models (3 algorithms x 3 seeds, plus ablations)
logs/        training logs and evaluation curves
results/     evaluation tables (CSV)
figures/     plots
app.py       launches the UI locally
```

## Run the UI locally

```bash
pip install -r requirements.txt
python app.py
```

Then open the printed local address.

## Reproduce

The notebooks were run on Kaggle (CPU, no GPU needed) in order: `01`, `02`, `03`, `04`.
Each notebook reads the saved output of the previous ones. The data comes from the Kaggle dataset
[bryanpark/sudoku](https://www.kaggle.com/datasets/bryanpark/sudoku), which is not included here.

## Author

Marc Wassim
