def update_q_value(
    current_q,
    reward,
    next_max_q,
    learning_rate,
    gamma,
    done,
):
    # Set the target value
    if done:
        target = reward
    else:
        target = reward + gamma * next_max_q

    # Calculate the TD error
    td_error = target - current_q

    # Update the Q-value
    new_q = current_q + learning_rate * td_error

    # Return the updated Q-value and TD error
    return new_q, td_error