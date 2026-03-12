import argparse
import sys
import os
import time
from collections import deque
import numpy as np

# Add the project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.environment.atari_env_wrapper import make_atari_env
from src.agent.dqn_agent import DQNAgent
from src.config.config import settings

# For TensorBoard
from torch.utils.tensorboard import SummaryWriter

def parse_args():
    parser = argparse.ArgumentParser(description="Train DQN Agent on Atari")
    parser.add_argument("--game", type=str, default=settings.atari_game_id, help="Atari Game ID")
    parser.add_argument("--episodes", type=int, default=settings.max_episodes, help="Number of episodes to train")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Initialize environment
    print(f"Initializing Environment: {args.game}")
    env = make_atari_env(env_id=args.game)
    
    # Initialize Agent
    agent = DQNAgent(action_space=env.action_space, config=settings)
    
    # Check if a model checkpoint exists and load it
    agent.load_model(settings.model_path)
    
    # Initialize TensorBoard Writer
    run_name = f"DQN_{args.game}_{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    print(f"TensorBoard logging to: runs/{run_name}")

    # Track metrics
    window_length = 50
    recent_rewards = deque(maxlen=window_length)
    best_avg_reward = -float('inf')
    
    warmup_steps = 1000 # Minimum steps before training
    total_steps = agent.steps_done

    for episode in range(1, args.episodes + 1):
        state, _ = env.reset()
        episode_reward = 0
        episode_loss = []
        episode_q = []
        episode_steps = 0
        
        start_time = time.time()
        
        while True:
            # Select and perform an action
            action, metrics = agent.select_action(state)
            
            # Step environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store transition
            agent.store_transition(state, action, reward, next_state, done)
            
            # Move to the next state
            state = next_state
            episode_reward += reward
            episode_steps += 1
            total_steps += 1
            
            if metrics['mean_q'] > 0:
                episode_q.append(metrics['mean_q'])
                
            # Perform one step of the optimization (on the policy network)
            if total_steps > warmup_steps:
                loss = agent.optimize_model()
                if loss is not None:
                    episode_loss.append(loss)
            
            # Update the target network
            if total_steps % settings.target_update_freq == 0:
                agent.update_target_network()
                
            if done:
                break
                
        duration = time.time() - start_time
        recent_rewards.append(episode_reward)
        avg_reward = np.mean(recent_rewards)
        
        # Log episode metrics
        avg_loss = np.mean(episode_loss) if episode_loss else 0.0
        avg_q = np.mean(episode_q) if episode_q else 0.0
        current_epsilon = agent.exploration.get_epsilon(total_steps)
        
        writer.add_scalar("Train/Total_Reward", episode_reward, episode)
        writer.add_scalar("Train/Average_Reward", avg_reward, episode)
        writer.add_scalar("Train/Average_Q", avg_q, episode)
        writer.add_scalar("Train/Loss", avg_loss, episode)
        writer.add_scalar("Train/Epsilon", current_epsilon, episode)
        writer.add_scalar("Train/Episode_Duration", duration, episode)
        writer.add_scalar("Train/Episode_Steps", episode_steps, episode)
        
        print(f"Episode {episode}/{args.episodes} | Reward: {episode_reward} | "
              f"Avg Reward: {avg_reward:.2f} | Epsilon: {current_epsilon:.3f} | Steps: {episode_steps}")
        
        # Checkpointing
        if episode % 50 == 0 or avg_reward > best_avg_reward:
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
            agent.save_model(settings.model_path)
            print(f"[*] Checkpoint saved at {settings.model_path}")
            
            # Early Stopping check
            if avg_reward >= 15.0 and len(recent_rewards) == window_length: # Pong threshold
                print(f"Early stopping at episode {episode} as average reward reached {avg_reward:.2f}")
                agent.save_model(settings.model_path)
                break

    print("Training Completed.")
    writer.close()
    env.close()

if __name__ == "__main__":
    main()
