"""
Unit 3: Reinforcement Learning Training & Convergence Analysis
Trains Tabular Q-Learning and Deep Q-Network (DQN) for link optimization.
Plots learning curves, packet drop rate, and throughput vs SNR.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from .wireless_env import CognitiveRadioEnv
from .q_learning_agent import TabularQLearningAgent
from .dqn_agent import DQNAgent

def run_unit3_pipeline(output_dir="artifacts/unit3", episodes=250):
    os.makedirs(output_dir, exist_ok=True)
    env = CognitiveRadioEnv()
    
    q_agent = TabularQLearningAgent(action_dim=env.action_dim)
    dqn_agent = DQNAgent(state_dim=env.state_dim, action_dim=env.action_dim)
    
    print(f"[Unit 3] Training Tabular Q-Learning for {episodes} episodes...")
    q_rewards = []
    for ep in range(1, episodes + 1):
        emergency = 1.0 if ep % 5 == 0 else 0.0
        state = env.reset(emergency_flag=emergency)
        total_r = 0
        done = False
        while not done:
            action = q_agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            q_agent.update(state, action, reward, next_state, done)
            state = next_state
            total_r += reward
        q_rewards.append(total_r)
        
    print(f"[Unit 3] Training Deep Q-Network (DQN) for {episodes} episodes...")
    dqn_rewards = []
    dqn_throughputs = []
    
    for ep in range(1, episodes + 1):
        emergency = 1.0 if ep % 5 == 0 else 0.0
        state = env.reset(emergency_flag=emergency)
        total_r = 0
        ep_tp = 0
        done = False
        while not done:
            action = dqn_agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            dqn_agent.store_transition(state, action, reward, next_state, done)
            dqn_agent.update()
            state = next_state
            total_r += reward
            ep_tp += info["throughput"]
            
        dqn_agent.decay_epsilon()
        dqn_rewards.append(total_r)
        dqn_throughputs.append(ep_tp)
        
        if ep % 50 == 0 or ep == episodes:
            print(f"Episode {ep:3d}/{episodes:3d} | Avg Reward (Last 20): {np.mean(dqn_rewards[-20:]):.2f} | Epsilon: {dqn_agent.epsilon:.3f}")
            
    # Smoothing filter for plotting
    window = 15
    q_smooth = np.convolve(q_rewards, np.ones(window)/window, mode='valid')
    dqn_smooth = np.convolve(dqn_rewards, np.ones(window)/window, mode='valid')
    
    # Plot Convergence Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    ax1.plot(q_smooth, label='Tabular Q-Learning', color='#e67e22', lw=2)
    ax1.plot(dqn_smooth, label='Deep Q-Network (DQN)', color='#2980b9', lw=2)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Cumulative Reward')
    ax1.set_title('Unit 3: RL Convergence (DQN vs Q-Learning)')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # Plot Throughput Growth
    tp_smooth = np.convolve(dqn_throughputs, np.ones(window)/window, mode='valid')
    ax2.plot(tp_smooth, color='#27ae60', lw=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Throughput (Packets Delivered)')
    ax2.set_title('DQN Throughput Improvement over Training')
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "rl_convergence_rewards.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    
    # Save DQN Weights
    model_path = os.path.join(output_dir, "dqn_agent.pt")
    torch.save(dqn_agent.policy_net.state_dict(), model_path)
    
    print(f"\n[Unit 3] DQN Policy saved to {model_path}")
    print(f"[Unit 3] RL Convergence plot saved to {plot_path}")
    return dqn_agent

if __name__ == "__main__":
    run_unit3_pipeline()
