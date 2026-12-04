# GridWorld Q-Learning

A Python implementation of tabular Q-learning for navigation in a 5 × 5 GridWorld. The project includes a random-agent baseline, training curves, and an evaluation script for the learned policy.

## Quick start

Run these commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib
python src/train.py
python src/analyze_results.py
python src/evaluate_metrics.py
```

Training saves the Q-table to `models/q_table.npy` and the episode logs to `results/`. The analysis script generates the figures below. Run `python src/evaluate.py` to see the trained agent move through the grid step by step.

## Environment and training

The agent starts at `(0, 0)` and moves up, down, left, or right to reach `(4, 4)`. The obstacle cells are `(1, 1)`, `(2, 1)`, and `(3, 3)`. A valid move earns −0.1, an attempt to enter an obstacle or leave the grid earns −1 and leaves the agent in place, and reaching the goal earns +10 and ends the episode.

The agent uses its grid position to index the Q-table and selects actions using epsilon-greedy exploration. It trains for 1,000 episodes with a 100-step limit, a learning rate of 0.1, and a discount factor of 0.9. Epsilon starts at 1.0 and is multiplied by 0.995 after each episode down to a minimum of 0.05.

## Results

| Training metric | First 100 episodes | Last 100 episodes |
| --- | ---: | ---: |
| Mean episode reward | −4.01 | 9.15 |
| Mean episode length | 36.61 steps | 8.38 steps |

With exploration disabled, the trained agent reached the goal in all 100 evaluation episodes. Each episode took 8 steps, a shortest path on this map, and earned a total reward of 9.30.

The evaluation used the training map and a fixed starting position. The deterministic setup repeated the same trajectory across all 100 episodes. Evaluation on unseen maps is future work.

### Training curves

![Episode reward during training](results/reward_curve.png)

![Episode length during training](results/episode_length_curve.png)
