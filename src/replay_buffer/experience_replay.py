import numpy as np
import torch

class ExperienceReplayBuffer:
    """
    Optimized Replay Buffer using preallocated numpy arrays.
    Avoids iteration over python lists during sampling.
    """
    def __init__(self, capacity: int, state_shape: tuple = (4, 84, 84)):
        self.capacity = capacity
        # Preallocate memory
        self.states = np.empty((capacity, *state_shape), dtype=np.uint8)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_states = np.empty((capacity, *state_shape), dtype=np.uint8)
        self.dones = np.empty(capacity, dtype=bool)
        
        self.idx = 0
        self.size = 0
        
    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        """
        Store a transition in the buffer.
        """
        self.states[self.idx] = state
        self.actions[self.idx] = action
        self.rewards[self.idx] = reward
        self.next_states[self.idx] = next_state
        self.dones[self.idx] = done
        
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        
    def sample(self, batch_size: int, device=None):
        """
        Sample a batch of transitions uniformly.
        Returns PyTorch tensors mapped to the target device.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
        indices = np.random.randint(0, self.size, size=batch_size)
        
        states = torch.as_tensor(self.states[indices], device=device)
        actions = torch.as_tensor(self.actions[indices], device=device)
        rewards = torch.as_tensor(self.rewards[indices], device=device)
        next_states = torch.as_tensor(self.next_states[indices], device=device)
        dones = torch.as_tensor(self.dones[indices], device=device)
        
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return self.size
