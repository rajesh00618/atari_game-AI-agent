import torch
import torch.nn as nn
import torch.nn.functional as F

class QNetwork(nn.Module):
    """
    Standard DQN Architecture proposed by DeepMind for Atari 2600.
    Expects input shape of (Batch, Channels, Height, Width) -> (B, 4, 84, 84).
    """
    def __init__(self, in_channels, num_actions):
        super(QNetwork, self).__init__()
        
        # Convolutional Layers
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        
        # Fully Connected Layers
        # To calculate the linear input size:
        # 84x84 -> conv1(8,4) -> 20x20
        # 20x20 -> conv2(4,2) -> 9x9
        # 9x9   -> conv3(3,1) -> 7x7
        # 7*7*64 = 3136
        self.fc1 = nn.Linear(3136, 512)
        self.fc2 = nn.Linear(512, num_actions)
        
    def forward(self, x):
        """
        Calculates Q-values for each action.
        x: torch.Tensor of shape (B, 4, 84, 84), normally of type uint8 or float32.
           If uint8, it should be normalized to [0, 1] before being passed here.
        """
        # Normalize input if it's not already
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
            
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        x = F.relu(self.fc1(x))
        q_values = self.fc2(x)
        return q_values
