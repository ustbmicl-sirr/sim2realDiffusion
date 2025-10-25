# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This is a sim2real visual navigation research project combining three navigation model families (GNM, ViNT, NoMaD) with Diffusion Policy for goal-conditioned robot navigation. The project is a graduate thesis work focused on using diffusion models for navigation tasks.

**Primary Focus**: The main approach being used is **NoMaD** (Goal Masking Diffusion Policies for Navigation and Exploration).

## Repository Structure

The codebase has two major components that work together:

### 1. `train/` - Visual Navigation Models Training
Training infrastructure for GNM, ViNT, and NoMaD models:
- `train.py`: Main training script - supports all three model types (GNM, ViNT, NoMaD)
- `evaluate_nomad.py`: Evaluation script specifically for NoMaD models
- `vint_train/models/`: Model implementations
  - `gnm/`: General Navigation Model
  - `vint/`: Visual Navigation Transformer (ViNT)
  - `nomad/`: NoMaD implementation (primary focus)
- `vint_train/data/`: Dataset handling and data utilities
- `config/`: Training configurations for each model (defaults.yaml, gnm.yaml, vint.yaml, nomad.yaml)

### 2. `diffusion_policy/` - Diffusion Policy Framework
Stanford's Diffusion Policy implementation:
- `diffusion_policy/model/diffusion/`: Contains `ConditionalUnet1D` used by NoMaD
- `diffusion_policy/workspace/`: Training workspace implementations
- `diffusion_policy/config/`: Task and workspace configurations
- `diffusion_policy/dataset/`: Dataset implementations for various tasks
- `diffusion_policy/policy/`: Policy implementations

### 3. `deployment/` - Robot Deployment
ROS-based deployment scripts for LoCoBot/TurtleBot2:
- Scripts for recording topological maps, navigation, and exploration
- Not actively used in current research focus

## Environment Setup

### Training Environment
```bash
# Create conda environment for training
conda env create -f train/train_environment.yml
conda activate vint_train

# Install packages
pip install -e train/
pip install -e diffusion_policy/
```

**Key Dependencies**: PyTorch, diffusers==0.11.1, wandb, efficientnet-pytorch, opencv-python

### Deployment Environment (if needed)
```bash
conda env create -f deployment/deployment_environment.yaml
conda activate vint_deployment
```

## Common Development Commands

### Training

**Train NoMaD model** (primary use case):
```bash
cd train
python train.py --config config/nomad.yaml
```

**Train other models**:
```bash
python train.py --config config/vint.yaml
python train.py --config config/gnm.yaml
```

**Key training parameters** (in config YAML):
- `model_type`: "nomad", "vint", or "gnm"
- `vision_encoder`: "nomad_vint" (NoMaD's vision encoder)
- `batch_size`: Default 256
- `epochs`: Default 100
- `gpu_ids`: List of GPU IDs to use
- `use_wandb`: Enable/disable Weights & Biases logging

### Evaluation

**Evaluate NoMaD model**:
```bash
cd train
python evaluate_nomad.py --config-path "config/nomad.yaml"
```

This script:
- Loads a trained NoMaD model checkpoint
- Evaluates on test trajectories with goal-conditioned navigation
- Outputs predicted vs ground-truth trajectories
- Saves visualization plots to `train/evaluation_plots/`

**Output format**: Predicted subgoal waypoints as [x, y] coordinates in the robot's local frame

### Data Processing

**Process ROS bags into training format**:
```bash
cd train
python process_bags.py --data_folder <path> --output_folder <output>
```

**Create train/test splits**:
```bash
python data_split.py --dataset_folder <path>
```

**Expected dataset structure**:
```
<dataset_name>/
├── <traj_1>/
│   ├── 0.jpg
│   ├── 1.jpg
│   ├── ...
│   └── traj_data.pkl  # Contains 'position' [T,2], 'yaw' [T]
├── <traj_2>/
│   └── ...
```

### Adding Custom Datasets

1. Process data to match expected structure above
2. Add dataset config to `train/vint_train/data/data_config.yaml`:
```yaml
<dataset_name>:
  metric_waypoint_spacing: <avg_distance_in_meters>
```
3. Add to training config (e.g., `train/config/nomad.yaml`):
```yaml
datasets:
  <dataset_name>:
    data_folder: <path_to_dataset>
    train: data/data_splits/<dataset_name>/train/
    test: data/data_splits/<dataset_name>/test/
    end_slack: 0
    goals_per_obs: 1
    negative_mining: True
```

## Architecture Details

### NoMaD Model Architecture

NoMaD combines three components:
1. **Vision Encoder** (`NoMaD_ViNT`): EfficientNet-B0 backbone + multi-head attention for temporal context aggregation
2. **Noise Prediction Network** (`ConditionalUnet1D`): 1D U-Net for diffusion-based action generation
3. **Distance Prediction Network** (`DenseNetwork`): Predicts distance to goal

**Key architectural decisions**:
- Uses diffusion model for action prediction (default 10 diffusion iterations)
- Goal masking during training (50% probability) enables exploration capability
- Actions are trajectory predictions (not single-step), default 8 waypoints
- Robot pose is NOT a network input - pose is only used to transform world coordinates to robot-local frame for supervision
- Batch normalization replaced with Group Normalization for better diffusion training

### Training Loop Flow

For NoMaD (`train_eval_loop_nomad` in `vint_train/training/train_eval_loop.py`):
1. Sample batch: observation images (context of 3 frames), goal image, ground-truth action trajectory
2. Forward pass:
   - Vision encoder processes obs + goal → latent embedding
   - Add noise to ground-truth actions (diffusion forward process)
   - Noise prediction network predicts noise
   - Distance network predicts distance to goal
3. Loss computation: Diffusion loss + distance prediction loss (weighted by alpha)
4. Backward pass and optimization

### Key Configuration Parameters

**Model dimensions**:
- `context_size`: Number of observation frames (default: 3)
- `len_traj_pred`: Trajectory prediction horizon (default: 8 waypoints)
- `encoding_size`: Vision encoder output dimension (default: 256)
- `down_dims`: U-Net downsampling dimensions [64, 128, 256]

**Distance/action bounds**:
- Distance range for sampling: 0-20 meters
- Action prediction range: 3-20 meters (minimum distance for meaningful prediction)

**Goal masking**:
- `goal_mask_prob`: 0.5 means 50% of training samples mask the goal (exploration training)

## Available Datasets

Currently used: **GoStanford2 (Modified)** - publicly available dataset with trajectories in Stanford campus

Other public datasets mentioned (requires download):
- RECON
- TartanDrive
- SCAND
- SACSoN/HuRoN

## Model Checkpoints

Pre-trained models should be placed in:
- Training: `train/logs/<project_name>/<run_name>/latest.pth`
- Deployment: `deployment/model_weights/`

Load a checkpoint by adding to config:
```yaml
load_run: <project_name>/<run_name>
```

## Known Issues & Notes

1. **Provided NoMaD checkpoint issue**: The pre-trained nomad.pth model predicts waypoints near zero, suggesting it may be corrupted or trained on different data
2. **Pose not an input**: Robot pose/odometry is used for coordinate transformation during training label generation, NOT as a network input feature
3. **WandB entity**: Update `entity="gnmv2"` in train.py:393 to your own WandB entity
4. **Evaluation outputs**: Located in `train/evaluation_plots/`

## File Naming Conventions

- Chinese README files: `原有README.md` (original project README)
- Config files use lowercase with underscores: `train_diffusion_unet_hybrid_workspace.yaml`
- Model checkpoints: `latest.pth` or `epoch=XXXX-test_mean_score=X.XXX.ckpt`

## Testing Philosophy

This is research code - testing is primarily done through:
1. Training runs with WandB logging
2. Visual inspection of predicted trajectories via `evaluate_nomad.py`
3. Real robot deployment (deployment/ scripts, less actively used)
