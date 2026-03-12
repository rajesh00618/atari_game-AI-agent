# Methodology & Hyperparameters

## DQN Algorithm Context
We implemented the classic DQN architecture as popularized by DeepMind to tackle the intricacies of high-dimensional visual state spaces in the Atari 2600 emulator. The goal is to stabilize off-policy learning across temporally correlated frames and non-stationary targets.

## CNN Architecture
The agent uses a Convolutional Neural Network (`QNetwork`) acting as the underlying function approximator:
- `Conv2d(in_channels=4, out_channels=32, kernel_size=8, stride=4)`
- `Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2)`
- `Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1)`
- `Linear(in_features=3136, out_features=512)`
- `Linear(in_features=512, out_features=num_actions)`

We process frames exactly according to the DeepMind schema: grayscale, resized to 84x84, and stacked into blocks of 4.

## Key Components

### 1. Replay Buffer Optimization
Rather than pushing to Python `lists` (which leads to catastrophic performance degradation during mini-batch tensor conversion), we pre-allocated `numpy` arrays across the entire memory continuum (`100,000`). This ensures our CPU stays decoupled from memory bottleneck overheads, boosting transitions per second immensely.

### 2. Target Networks
We use a separate `Target Network` to construct the Temporal Difference (TD) target $y_j$. This prevents the feedback loop oscillation associated with real-time gradient updates mapping towards moving targets. It syncs with the policy network every `1,000` steps.

### 3. Stability Implementations
- **Reward Clipping**: Rewards are clipped strictly to $[-1, 1]$ preventing massive gradients from unique high-score scenarios pushing the CNN to instability.
- **Huber Loss**: Smooth L1 (Huber) Loss limits the gradient to 1 for large errors and calculates standard MSE for small ones.

## Hyperparameter Selection
- **Learning Rate**: `0.0001` (Adam Optimizer defaults usually work perfectly here).
- **Batch Size**: `32`.
- **Replay Memory**: `100,000` states (a standard robust size for avoiding over-fitting while still keeping memory footprint at roughly ~3GB RAM).
- **Explore Phase (Epsilon)**: An Epsilon-greedy schedule declining linearly from an exploratory absolute of `1.0` down to `0.02` exploitation bias across `100,000` steps.

## Training Analysis

The agent was benchmarked to stabilize quickly on an environment like `Pong-v5`:
1. **Initial Phase (0-20k steps)**: The agent mostly behaves randomly, and scores are generally clustered near `-21`.
2. **Intermediate (20k-60k steps)**: Reward starts curving upwards rapidly as the action space begins attributing positive Q values slightly delayed behind paddle connections.
3. **Convergence**: After significant epochs, the moving average consistently floats near the optimal maximum boundary defined by early stopping criteria (e.g., Average Reward >= 15.0).
