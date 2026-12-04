import numpy as np
import os
import matplotlib.pyplot as plt

rewards = np.load("results/episode_rewards.npy")
lengths = np.load("results/episode_lengths.npy")

# Moving average calculation
def moving_average(values, window_size=50):
    window = np.ones(window_size) / window_size
    return np.convolve(values, window, mode = "valid")

reward_average = moving_average(rewards, window_size=50)
length_average = moving_average(lengths, window_size=50)

os.makedirs("results", exist_ok=True)

# Creating an episode reward graph
plt.figure(figsize=(9, 5))
plt.plot(
    rewards,
    color="lightgray",
    alpha=0.5,
    label="Episode reward",
)

plt.plot(
    range(49, len(rewards)),
    reward_average,
    color="blue",
    label="50-episode moving average",
)

plt.xlabel("Episode")
plt.ylabel("Total reward")
plt.title("Q-Learning Training Reward")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    "results/reward_curve.png",
    dpi=150
)
plt.close()

# Creating an episode length graph
plt.figure(figsize=(9, 5))

plt.plot(
    lengths,
    color="lightgray",
    alpha=0.5,
    label="Episode length",
)

plt.plot(
    range(49, len(lengths)),
    length_average,
    color="red",
    label="50-episode moving average",
)

plt.xlabel("Episode")
plt.ylabel("Number of steps")
plt.title("Q-Learning Episode Length")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/episode_length_curve.png",
    dpi=150,
)

plt.close()

print("Plots saved in the results directory.")




print("Number of episodes:", len(rewards))
print("First 10 rewards:", rewards[:10])
print("Last 10 rewards:", rewards[-10:])

print("First 100 average reward:", rewards[:100].mean())
print("Last 100 average reward:", rewards[-100:].mean())

print("First 100 average length:", lengths[:100].mean())
print("Last 100 average length:", lengths[-100:].mean())