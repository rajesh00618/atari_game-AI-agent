import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os

from src.agent.q_network import QNetwork
from src.agent.exploration import EpsilonGreedy
from src.replay_buffer.experience_replay import ExperienceReplayBuffer

class DQNAgent:
    def __init__(self, action_space, config):
        self.action_space = action_space
        self.config = config
        
        # Decide Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Networks (4 stacked frames = 4 input channels)
        num_actions = action_space.n
        self.policy_net = QNetwork(4, num_actions).to(self.device)
        self.target_net = QNetwork(4, num_actions).to(self.device)
        
        # Initialize target network with the same weights
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval() # Target network is only used for inference
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config.learning_rate)
        
        # Replay Buffer
        self.memory = ExperienceReplayBuffer(capacity=config.replay_buffer_size)
        
        # Exploration
        self.exploration = EpsilonGreedy(
            start_e=config.epsilon_start,
            end_e=config.epsilon_end,
            decay_steps=config.epsilon_decay_steps
        )
        
        self.steps_done = 0

    def select_action(self, state, evaluate=False):
        """
        Select action using epsilon greedy.
        If evaluate is True, completely bypass exploration (epsilon=0 implicitly)
        """
        # Convert state to tensor and add batch dimension
        # state is numpy array of shape (4, 84, 84) byte.
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0) / 255.0
        
        if evaluate:
            with torch.no_grad():
                q_values = self.policy_net(state_tensor)
                return q_values.max(1)[1].item()
                
        # Calculate current epsilon
        epsilon = self.exploration.get_epsilon(self.steps_done)
        
        import random
        if random.random() < epsilon:
            # Random Action
            action = self.action_space.sample()
            metrics = {'epsilon': epsilon, 'mean_q': 0.0}
        else:
            # Exploitation
            with torch.no_grad():
                q_values = self.policy_net(state_tensor)
                action = q_values.max(1)[1].item()
                mean_q = q_values.mean().item()
            metrics = {'epsilon': epsilon, 'mean_q': mean_q}
            
        self.steps_done += 1
        return action, metrics

    def update_target_network(self):
        """
        Hard update target network weights from policy network
        """
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def store_transition(self, state, action, reward, next_state, done):
        """
        Store experience in the replay memory
        """
        # Apply reward clipping
        clipped_reward = max(-1.0, min(reward, 1.0))
        self.memory.add(state, action, clipped_reward, next_state, done)

    def optimize_model(self):
        """
        Sample from memory and optimize the policy network.
        """
        if len(self.memory) < self.config.batch_size:
            return None # Not enough memory to train
            
        states, actions, rewards, next_states, dones = self.memory.sample(self.config.batch_size, self.device)
        
        # states and next_states are uint8 [0, 255], normalize to float32 [0.0, 1.0]
        states = states.float() / 255.0
        next_states = next_states.float() / 255.0
        
        # Current Q values
        # policy_net(states) returns Q values for all actions. 
        # We use gather to select the Q values corresponding to the active actions.
        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Target Q values
        with torch.no_grad():
            # max(1)[0] gives the maximum Q value for the next states across all actions
            next_q_values = self.target_net(next_states).max(1)[0]
            # Zero out next Q values if the state is terminal
            next_q_values[dones] = 0.0
            
            # Bellman Equation
            expected_q_values = rewards + (self.config.gamma * next_q_values)
            
        # Compute Huber loss (Smooth L1 Loss)
        loss = F.smooth_l1_loss(q_values, expected_q_values)
        
        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability
        for param in self.policy_net.parameters():
            if param.grad is not None:
                param.grad.data.clamp_(-1, 1)
                
        self.optimizer.step()
        
        return loss.item()
        
    def save_model(self, path):
        """
        Save the policy network weights and optimizer state.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'steps_done': self.steps_done
        }, path)

    def load_model(self, path):
        """
        Load the network and optimizer weights from a file.
        """
        if not os.path.exists(path):
            return False
            
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.steps_done = checkpoint.get('steps_done', 0)
        
        print(f"Loaded checkpoint from {path} (Step: {self.steps_done})")
        return True
