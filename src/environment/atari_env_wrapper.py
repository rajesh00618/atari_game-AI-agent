import gymnasium as gym
import numpy as np
import cv2
from collections import deque
import ale_py

gym.register_envs(ale_py)

class MaxAndSkipEnv(gym.Wrapper):
    """
    Return only every `skip`-th frame (frameskipping)
    and return the max between the two last frames.
    """
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip
        # Add buffer for the last two recent observations
        self._obs_buffer = np.zeros((2,) + env.observation_space.shape, dtype=env.observation_space.dtype)

    def step(self, action):
        total_reward = 0.0
        terminated = truncated = False
        info = {}
        for i in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            
            if i == self._skip - 2:
                self._obs_buffer[0] = obs
            if i == self._skip - 1:
                self._obs_buffer[1] = obs
            
            total_reward += reward
            if terminated or truncated:
                break
        
        # Max over the last two frames
        max_frame = self._obs_buffer.max(axis=0)
        return max_frame, total_reward, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._obs_buffer[0] = obs
        self._obs_buffer[1] = obs
        return obs, info

class WarpFrame(gym.ObservationWrapper):
    """
    Convert to grayscale and resize to 84x84.
    """
    def __init__(self, env, width=84, height=84):
        super().__init__(env)
        self.width = width
        self.height = height
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(self.height, self.width), dtype=np.uint8
        )

    def observation(self, frame):
        # frame is typically (210, 160, 3) representing RGB
        # Convert to grayscale
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        # Resize using INTER_AREA for downsampling
        frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return frame

class FrameStack(gym.Wrapper):
    """
    Stack `n_frames` last frames.
    Returns lazy list or numpy array of (n_frames, 84, 84)
    """
    def __init__(self, env, n_frames=4):
        super().__init__(env)
        self.n_frames = n_frames
        self.frames = deque([], maxlen=n_frames)
        
        obs_shape = env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(n_frames, *obs_shape), dtype=env.observation_space.dtype
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.n_frames):
            self.frames.append(obs)
        return self._get_ob(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return self._get_ob(), reward, terminated, truncated, info

    def _get_ob(self):
        # We return a stacked numpy array (N, H, W)
        return np.stack(self.frames, axis=0)

def make_atari_env(env_id="Pong-v5", skip=4, stack=4):
    """
    Create a complete wrapped environment ready for DQN training.
    """
    # use v5 environment, requires 'gymnasium[atari,accept-rom-license]'
    env = gym.make(f"ALE/{env_id}")
    env = MaxAndSkipEnv(env, skip=skip)
    env = WarpFrame(env, width=84, height=84)
    env = FrameStack(env, n_frames=stack)
    return env
