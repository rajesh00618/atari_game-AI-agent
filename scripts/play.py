import argparse
import sys
import os
import gymnasium as gym

# Add the project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.environment.atari_env_wrapper import make_atari_env
from src.agent.dqn_agent import DQNAgent
from src.config.config import settings

def parse_args():
    parser = argparse.ArgumentParser(description="Record Gameplay of DQN Agent")
    parser.add_argument("--game", type=str, default=settings.atari_game_id, help="Atari Game ID")
    parser.add_argument("--model", type=str, default=settings.model_path, help="Path to checkpoint")
    parser.add_argument("--output", type=str, default="gameplay_videos/demo", help="Base directory and name prefix for video")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Extract directory from output
    output_dir = os.path.dirname(args.output)
    if not output_dir:
        output_dir = "."
        
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading Environment: {args.game}")
    
    # Standard wrapped env
    base_env = make_atari_env(env_id=args.game)
    
    # To record video we need to grab the underlying RGB representation
    # Standard recording must occur before grayscale wrapping if we want colorful video,
    # but the API requires the wrapped environment for the agent.
    # Gymnasium's render_mode="rgb_array" allows video recording.
    
    # We must patch the env to include video recording just before our wrappers
    env_with_render = gym.make(f"ALE/{args.game}", render_mode="rgb_array")
    env_with_render = gym.wrappers.RecordVideo(
        env_with_render, 
        video_folder=output_dir, 
        name_prefix="demo",
        episode_trigger=lambda x: True
    )
    
    # Apply our custom wrappers over it
    from src.environment.atari_env_wrapper import MaxAndSkipEnv, WarpFrame, FrameStack
    env = MaxAndSkipEnv(env_with_render, skip=4)
    env = WarpFrame(env, width=84, height=84)
    env = FrameStack(env, n_frames=4)
    
    agent = DQNAgent(action_space=env.action_space, config=settings)
    
    if not agent.load_model(args.model):
        print(f"Error: Could not load model from {args.model}")
        sys.exit(1)
        
    state, _ = env.reset()
    episode_reward = 0
    
    print("Recording gameplay...")
    while True:
        action = agent.select_action(state, evaluate=True)
        state, reward, terminated, truncated, _ = env.step(action)
        episode_reward += reward
        
        if terminated or truncated:
            break
            
    print(f"Gameplay recorded! Score: {episode_reward}")
    env.close()

if __name__ == "__main__":
    main()
