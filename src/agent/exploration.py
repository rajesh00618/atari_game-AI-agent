import math
import random

class EpsilonGreedy:
    """
    Epsilon-greedy exploration schedule using exponential decay.
    """
    def __init__(self, start_e: float, end_e: float, decay_steps: int):
        self.start_e = start_e
        self.end_e = end_e
        self.decay_steps = decay_steps
        
    def get_epsilon(self, step: int) -> float:
        """
        Calculate the current epsilon value using exponential decay.
        """
        # Linear decay:
        # fraction = min(1.0, float(step) / self.decay_steps)
        # return self.start_e + fraction * (self.end_e - self.start_e)
        
        # Exponential decay:
        epsilon = self.end_e + (self.start_e - self.end_e) * math.exp(-1. * step / self.decay_steps)
        return epsilon

    def select_action(self, q_values: list, env_action_space, step: int) -> int:
        """
        Selects an action based on epsilon-greedy policy.
        """
        epsilon = self.get_epsilon(step)
        if random.random() < epsilon:
            return env_action_space.sample()
        else:
            return max(range(len(q_values)), key=q_values.__getitem__)
