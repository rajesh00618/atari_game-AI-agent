# RL Atari Agent: End-to-End DQN Pipeline

This project implements a complete Reinforcement Learning (RL) MLOps pipeline for training a Deep Q-Network (DQN) to play Atari games, typically `Pong-v5`. Code is written in PyTorch from scratch to demonstrate fundamental RL architecture and MLOps deployment.

## Gameplay Demonstration
To see the agent in action, use the `play` script which creates an `.mp4` visualization in the `gameplay_videos` folder:
> *(A video file `demo.mp4` will be generated in `gameplay_videos/` after running the evaluation script via Docker.)*

## Architecture Overview
- **Environment Handling**: Custom Gymnasium wrappers for frame skipping (4 frames), pooling (max over last 2), resizing to 84x84, grayscale conversion, and stacking 4 frames.
- **DQN Agent**: A PyTorch CNN (`QNetwork`) acting as the policy and target networks, optimized via Adam and a smooth Huber loss constraint.
- **Experience Replay Buffer**: An optimized NumPy matrix buffer pre-allocating memory for fast sampling.
- **MLOps API**: A lightweight FastAPI system containerized via Docker to serve identical models cross-environment.

## Project Structure
```
├── src/           
│   ├── agent/             # DQN Agent, Epsilon-greedy, QNetwork
│   ├── api/               # FastAPI predict endpoint
│   ├── config/            # Hyperparameters and configs
│   ├── environment/       # Custom Gymnasium Wrappers
│   └── replay_buffer/     # Numpy Replay Buffer implementation
├── scripts/
│   ├── train.py           # Master training loop with TensorBoard
│   ├── evaluate.py        # Assessment without exploration
│   └── play.py            # Gymnasium Video generation
├── Dockerfile.train       # Build env for training
├── Dockerfile.inference   # Build env for API running
├── submission.yml         # Automation scripts for testing/playing
├── train_in_colab.ipynb   # Google Colab Notebook for free GPU training
├── .gitignore             # Ignored files (models, runs, cache)
└── ...
```

## Setup & Training Instructions

**1. Build Docker Containers**
Use the submission task:
```bash
docker build -t rl-agent-train -f Dockerfile.train . && \
docker build -t rl-agent-inference -f Dockerfile.inference .
```

**2. Train Model (Local or Server with NVIDIA GPU)**
```bash
docker run --rm --gpus all -v $(pwd)/models:/app/models rl-agent-train python scripts/train.py --game Pong-v5 --episodes 1000
```
*Note: Training output tracks to TensorBoard (`runs/` directory) and checkpoints to `models/latest_model.pth`.*

**3. Train Model (Google Colab / Free GPU)**
1. Upload `train_in_colab.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Change the runtime to **T4 GPU** (Runtime > Change runtime type).
3. Zip your local project folder (excluding models, cache, videos) and upload `atart-agent.zip` to Colab.
4. Run the notebook to train in the cloud!

**4. Evaluate Agent (Generate Gameplay Video)**
When training is done, your agent's brain is saved as `models/latest_model.pth`. You can generate a video of it playing:
```bash
docker run --rm -v $(pwd)/models:/app/models -v $(pwd)/gameplay_videos:/app/gameplay_videos rl-agent-train python scripts/play.py --game Pong-v5 --model models/latest_model.pth --output gameplay_videos/demo.mp4
```

**5. Run MLOps Inference API**
Once the model is built, you can spawn the lightweight API container (CPU is fine for inference):
```bash
docker run --rm -p 8000:8000 -v $(pwd)/models:/app/models rl-agent-inference
```
Send a JSON POST payload to `http://localhost:8000/predict` formatted with a `state` attribute mapping your `(4, 84, 84)` array matrix to receive an optimal action integer in response.
