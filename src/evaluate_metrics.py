import numpy as np

from environment import GridWorld
from q_learning_agent import QLearningAgent


NUM_EPISODES = 100
MAX_STEPS = 100

env = GridWorld()
agent = QLearningAgent(
    num_states=env.height * env.width,
    num_actions=4,
)

# Load the trained Q-table and disable exploration.
agent.q_table = np.load("models/q_table.npy")
agent.epsilon = 0.0

success_count = 0
episode_rewards = []
successful_lengths = []

for episode in range(NUM_EPISODES):
    position = env.reset()
    state = env.state_to_index(position)
    total_reward = 0.0

    for step in range(MAX_STEPS):
        action = agent.select_action(state)

        next_position, reward, done = env.step(action)
        next_state = env.state_to_index(next_position)

        total_reward += reward
        state = next_state

        if done:
            success_count += 1
            successful_lengths.append(step + 1)
            break

    episode_rewards.append(total_reward)

success_rate = success_count / NUM_EPISODES * 100
average_reward = np.mean(episode_rewards)

print(f"Episodes: {NUM_EPISODES}")
print(f"Success rate: {success_rate:.1f}%")
print(f"Average reward: {average_reward:.2f}")

if successful_lengths:
    average_length = np.mean(successful_lengths)
    print(f"Average successful path length: {average_length:.2f} steps")
else:
    print("Average successful path length: N/A")