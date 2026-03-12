from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import torch
import numpy as np
import os
import sys
import gymnasium as gym
import ale_py

gym.register_envs(ale_py)

# Setup imports from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.agent.q_network import QNetwork
from src.config.config import settings

# Global dictionary to hold loaded objects
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Determine device. Usually CPU for inference API unless GPU explicitly needed
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # Determine number of actions for the given Atari game
        env = gym.make(f"ALE/{settings.atari_game_id}")
        num_actions = env.action_space.n
        env.close()

        model = QNetwork(in_channels=4, num_actions=num_actions).to(device)
        
        if os.path.exists(settings.model_path):
            checkpoint = torch.load(settings.model_path, map_location=device, weights_only=True)
            model.load_state_dict(checkpoint['policy_net_state_dict'])
            model.eval()
            print(f"Loaded trained DQN from {settings.model_path}")
        else:
            print(f"Warning: No model found at {settings.model_path}. Evaluation will use random weights.")
            
        ml_models["model"] = model
        ml_models["device"] = device
        
    except Exception as e:
        print(f"Failed to load model on startup: {e}")
        ml_models["model"] = None
        
    yield
    # Clean up (if needed)
    ml_models.clear()

app = FastAPI(title="DQN Atari Agent API", lifespan=lifespan)

class PredictionRequest(BaseModel):
    state: list[list[list[float]]] = Field(..., description="4-stacked 84x84 array of frames")

class PredictionResponse(BaseModel):
    action: int

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    model = ml_models.get("model")
    device = ml_models.get("device")
    
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")
        
    try:
        # Convert state to tensor
        state_np = np.array(request.state, dtype=np.float32)
        
        # Check shape validity
        if state_np.shape != (4, 84, 84) and state_np.shape != (1, 4, 84, 84):
            raise ValueError(f"Invalid state shape {state_np.shape}. Expected (4, 84, 84).")
            
        if len(state_np.shape) == 3:
            state_tensor = torch.as_tensor(state_np, dtype=torch.float32).unsqueeze(0).to(device)
        else:
            state_tensor = torch.as_tensor(state_np, dtype=torch.float32).to(device)
            
        # Auto-scale if input appears to be in raw pixel ranges
        if state_tensor.max() > 1.05:
            state_tensor = state_tensor / 255.0
            
        # Inference
        with torch.no_grad():
            q_values = model(state_tensor)
            action = int(q_values.max(1)[1].item())
            
        return PredictionResponse(action=action)
        
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except (RuntimeError, IndexError) as re:
        raise HTTPException(status_code=500, detail=f"Prediction logic error: {str(re)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")
