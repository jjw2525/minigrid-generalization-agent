import numpy as np

class QLearningAgent:
    def __init__(
        self,
        num_states,
        num_actions,
        learning_rate=0.1,
        gamma=0.9,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.05,
    ):
        self.num_states = num_states
        self.num_actions = num_actions
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.q_table = np.zeros((self.num_states, self.num_actions))

    def select_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.num_actions)
        
        return np.argmax(self.q_table[state])
        
    def update(self, state, action, reward, next_state, done):
        current_q = self.q_table[state, action]
        
        if done:
            target = reward
        else:
            next_max_q = np.max(self.q_table[next_state])
            target = reward + self.gamma * next_max_q
        td_error = target - current_q
        self.q_table[state, action] = current_q + self.learning_rate * td_error

        return td_error
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon_decay * self.epsilon)