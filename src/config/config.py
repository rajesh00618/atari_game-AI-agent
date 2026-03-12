from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    atari_game_id: str = "Pong-v5"
    model_path: str = "models/latest_model.pth"
    
    # Training
    learning_rate: float = 0.0001
    replay_buffer_size: int = 100000
    batch_size: int = 32
    gamma: float = 0.99
    
    # Exploration
    epsilon_start: float = 1.0
    epsilon_end: float = 0.02
    epsilon_decay_steps: int = 100000
    
    # Updates
    target_update_freq: int = 1000
    max_episodes: int = 1000
    max_steps_per_episode: int = 10000
    
    class Config:
        env_file = ".env"

settings = Settings()
