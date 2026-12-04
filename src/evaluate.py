import numpy as np

from environment import GridWorld
from q_learning_agent import QLearningAgent

# Create the environment
env = GridWorld()

# Create the agent
agent = QLearningAgent(
    num_states=env.height * env.width,
    num_actions=4,
)

# Load the trained Q-table
agent.q_table = np.load("models/q_table.npy")

# Disable random exploration
agent.epsilon = 0.0

# Reset the environment
state_position = env.reset()
state_index = env.state_to_index(state_position)

env.render()

# Run the trained agent
reached_goal = False

for step in range(30):
    action = agent.select_action(state_index)

    next_position, reward, done = env.step(action)
    state_index = env.state_to_index(next_position)

    print(f"Action: {action}, Reward: {reward}")
    env.render()

    if done:
        reached_goal = True
        print(f"Goal reached in {step + 1} steps.")
        break

if not reached_goal:
    print("The agent did not reach the goal.")