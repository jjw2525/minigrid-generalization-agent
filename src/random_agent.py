import numpy as np
from environment import GridWorld

# Create and reset the environment
env = GridWorld()
state = env.reset()

# Set initial values
total_reward = 0
max_steps = 100

# Run the agent for up to 100 steps
for step in range(max_steps):
    # Select a random action
    action = np.random.randint(4)

    # Take the action
    next_state, reward, done = env.step(action)

     # Update the total reward and current state
    total_reward += reward
    state = next_state

    # Display the current environment
    env.render()
    print(f"step={step}, action={action}, reward={reward}")
    print()

    # Stop if the agent reaches the goal
    if done:
        print("Goal reached!")
        break

# Display the final reward
print(f"Total reward: {total_reward}")