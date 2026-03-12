import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.environment.atari_env_wrapper import make_atari_env
import numpy as np

def test_atari_env():
    env = make_atari_env("Pong-v5")
    obs, info = env.reset()
    
    assert obs.shape == (4, 84, 84), f"Wrong shape: {obs.shape}"
    assert obs.dtype == np.uint8, f"Wrong dtype: {obs.dtype}"
    print(f"Initial obs shape: {obs.shape}, dtype: {obs.dtype}")
    
    next_obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    assert next_obs.shape == (4, 84, 84), f"Wrong step shape: {next_obs.shape}"
    print(f"Step obs shape: {next_obs.shape}, reward: {reward}, done: {terminated or truncated}")
    print("Environment test passed!")

if __name__ == "__main__":
    test_atari_env()
