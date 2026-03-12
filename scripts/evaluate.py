import argparse
import sys
import os
import numpy as np

# Add the project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.environment.atari_env_wrapper import make_atari_env
from src.agent.dqn_agent import DQNAgent
from src.config.config import settings

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate DQN Agent on Atari")
    parser.add_argument("--game", type=str, default=settings.atari_game_id, help="Atari Game ID")
    parser.add_argument("--model", type=str, default=settings.model_path, help="Path to checkpoint")
    parser.add_argument("--episodes", type=int, default=100, help="Episodes to evaluate")
    return parser.parse_args()

def main():
    args = parse_args()
    
    print(f"Evaluating Environment: {args.game}")
    env = make_atari_env(env_id=args.game)
    
    agent = DQNAgent(action_space=env.action_space, config=settings)
    
    if not agent.load_model(args.model):
        print(f"Error: Could not load model from {args.model}")
        sys.exit(1)
        
    rewards = []
    for episode in range(1, args.episodes + 1):
        state, _ = env.reset()
        episode_reward = 0
        
        while True:
            # Evaluate flag set to True to disable exploration
            action = agent.select_action(state, evaluate=True)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            
            if terminated or truncated:
                break
                
        rewards.append(episode_reward)
        print(f"Episode {episode}: {episode_reward}")
        
    avg_reward = np.mean(rewards)
    print(f"---")
    print(f"Average Reward: {avg_reward:.2f}")

if __name__ == "__main__":
    main()
