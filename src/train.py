import numpy as np
import os
from environment import GridWorld
from q_learning_agent import QLearningAgent

num_episodes = 1_000
max_steps = 100

env = GridWorld()
agent = QLearningAgent(25, 4)

episode_rewards = []
episode_lengths = []

for episode in range(num_episodes):
    state_position = env.reset()
    state_index = env.state_to_index(state_position)

    total_reward = 0

    for step in range(max_steps):
        action = agent.select_action(state_index)
        next_position, reward, done = env.step(action)
        next_state_index = env.state_to_index(next_position)

        agent.update(state_index, action, reward, next_state_index, done)

        state_index = next_state_index
        total_reward += reward

        if done:
            break
    
    agent.decay_epsilon()

    episode_rewards.append(total_reward)
    episode_lengths.append(step + 1)

    if (episode + 1) % 100 == 0:
        recent_rewards = episode_rewards[-100:]
        average_reward = sum(recent_rewards) / len(recent_rewards)

        print(
            f"Episode {episode + 1}, "
            f"Average reward: {average_reward:.2f}, "
            f"Epsilon: {agent.epsilon:.3f}"
        )

os.makedirs("models", exist_ok=True)
np.save("models/q_table.npy", agent.q_table)

os.makedirs("results", exist_ok=True)
np.save(
    "results/episode_rewards.npy",
    np.array(episode_rewards),
)
np.save(
    "results/episode_lengths.npy",
    np.array(episode_lengths),
)

print("Q-table saved.")
print("Training results saved.")