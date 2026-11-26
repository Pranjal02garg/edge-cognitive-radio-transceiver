"""
Unit 3: Tabular Q-Learning Agent Baseline
Discretizes continuous state space into bins for tabular reinforcement learning.
Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
"""

import numpy as np

class TabularQLearningAgent:
    def __init__(self, action_dim=5, lr=0.1, gamma=0.95, epsilon=1.0, eps_decay=0.995, eps_min=0.05):
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.eps_decay = eps_decay
        self.eps_min = eps_min
        
        # State bins: SNR (5 bins), Queue (4 bins), Interference (3 bins), Emergency (2 bins)
        self.q_table = {}

    def _discretize_state(self, state):
        # state: [snr_norm, queue_norm, interference, battery_norm, emergency]
        snr_bin = min(4, int(state[0] * 5))
        queue_bin = min(3, int(state[1] * 4))
        interf_bin = min(2, int(state[2] * 3))
        emer_bin = int(state[4])
        return (snr_bin, queue_bin, interf_bin, emer_bin)

    def select_action(self, state, explore=True):
        discrete_s = self._discretize_state(state)
        if discrete_s not in self.q_table:
            self.q_table[discrete_s] = np.zeros(self.action_dim)
            
        if explore and np.random.rand() < self.epsilon:
            return np.random.randint(self.action_dim)
        return int(np.argmax(self.q_table[discrete_s]))

    def update(self, state, action, reward, next_state, done):
        s = self._discretize_state(state)
        s_next = self._discretize_state(next_state)
        
        if s not in self.q_table:
            self.q_table[s] = np.zeros(self.action_dim)
        if s_next not in self.q_table:
            self.q_table[s_next] = np.zeros(self.action_dim)
            
        best_next = np.max(self.q_table[s_next]) if not done else 0.0
        td_target = reward + self.gamma * best_next
        self.q_table[s][action] += self.lr * (td_target - self.q_table[s][action])
        
        if done:
            self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)
