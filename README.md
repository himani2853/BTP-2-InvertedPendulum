# InvertedPendulum: Hybrid Behavioral Cloning with Synthetic Data

This project explores hybrid behavioral cloning for the InvertedPendulum-v5 environment, combining real expert trajectories with synthetic data generated using two different generative models: CTGAN and PARModel (using DeepEcho). The goal is to investigate how synthetic data can augment limited real expert demonstrations to improve policy performance.

## Project Overview

The project implements a comprehensive pipeline that:
1. Trains an expert PPO agent on the InvertedPendulum environment
2. Collects expert trajectories from the trained agent
3. Generates synthetic trajectory data using CTGAN and PARModel
4. Trains behavioral cloning agents with different ratios of real vs synthetic data
5. Evaluates the performance of hybrid models across various data mixing ratios

## Project Structure

```
InvertedPendulum/
├── src/                          # Source code
│   ├── train_ppo.py              # Train expert PPO agent
│   ├── collect_trajs.py          # Collect expert trajectories
│   ├── train_ctgan.py            # Train CTGAN generative model
│   ├── generate_synth_data.py    # Generate synthetic data with CTGAN
│   ├── train_par_model.py        # Train PARModel generative model
│   ├── generate_par_data.py      # Generate synthetic data with PARModel
│   ├── train_hybrid_bc.py        # Train behavioral cloning with mixed data
│   ├── evaluate_hybrid.py        # Evaluate trained BC models
│   └── plots.py                  # Generate performance plots
├── data/                         # Data files
│   ├── expert_trajs_500k.npz     # Expert trajectories (500k timesteps)
│   ├── expert_trajs.npz          # Expert trajectories (smaller dataset)
│   ├── synthetic_trajs.npz       # CTGAN generated synthetic data
│   └── par_synthetic_trajs_500k.npz  # PARModel generated synthetic data
├── experts/                      # Trained expert models
│   └── ppo_invertedpendulum_500k.zip  # Expert PPO model
├── generators/                   # Trained generative models
│   ├── ctgan_model.pkl           # Trained CTGAN model
│   └── par_model_500k.pkl        # Trained PARModel
├── agents/                       # Trained behavioral cloning models
│   ├── bc_ratio_*.pt             # CTGAN-based BC models
│   └── par_bc_ratio_*.pt         # PARModel-based BC models
└── results/                      # Evaluation results and plots
    ├── eval_results_best.csv     # CTGAN evaluation results
    ├── par_eval_results_best.csv # PARModel evaluation results
    └── *.png                     # Performance plots
```

## Dependencies

The project requires the following python3 packages:
- `gymnasium` - OpenAI Gym environment
- `stable-baselines3` - PPO implementation
- `torch` - Neural network training
- `numpy` - Numerical computations
- `pandas` - Data manipulation
- `ctgan` - CTGAN generative model
- `deepecho` - PARModel implementation
- `sklearn` - Data splitting and preprocessing
- `matplotlib` - Plotting
- `seaborn` - Statistical plotting
- `tqdm` - Progress bars
- `joblib` - Model serialization

Install dependencies:
```bash
pip install gymnasium stable-baselines3 torch numpy pandas ctgan deepecho scikit-learn matplotlib seaborn tqdm joblib
```

## Usage Guide

Follow these steps in order to reproduce the complete experimental pipeline:

### 1. Train Expert PPO Agent
```bash
cd src
python3 train_ppo.py
```
This creates an expert PPO agent trained on InvertedPendulum-v5 for 500k timesteps and saves it to `experts/ppo_invertedpendulum_500k.zip`.

### 2. Collect Expert Trajectories
```bash
python3 collect_trajs.py
```
Collects 500 episodes of expert trajectories and saves them to `data/expert_trajs_500k.npz`.

### 3. Generate Synthetic Data

#### Option A: Using CTGAN
```bash
python3 train_ctgan.py           # Train CTGAN model
python3 generate_synth_data.py   # Generate synthetic data
```

#### Option B: Using PARModel (Recommended)
```bash
python3 train_par_model.py       # Train PARModel
python3 generate_par_data.py     # Generate synthetic data
```

### 4. Train Hybrid Behavioral Cloning Models
```bash
python3 train_hybrid_bc.py
```
This trains BC models with different ratios of real vs synthetic data (0.0, 0.1, 0.25, 0.5, 0.75, 1.0) and saves models to the `agents/` directory.

### 5. Evaluate Trained Models
```bash
python3 evaluate_hybrid.py
```
Evaluates all trained models across multiple seeds and saves results to `results/eval_results_best.csv` or `results/par_eval_results_best.csv`.

### 6. Generate Performance Plots
```bash
python3 plots.py
```
Creates performance visualization plots and saves them to the `results/` directory.

## Key Files and Components

### Core Training Scripts

- **`train_ppo.py`**: Trains an expert PPO agent using Stable Baselines3
- **`collect_trajs.py`**: Collects expert demonstration trajectories
- **`train_hybrid_bc.py`**: Main behavioral cloning training script with data mixing capabilities

### Generative Models

- **`train_ctgan.py`**: Trains a CTGAN model on expert trajectories
- **`train_par_model.py`**: Trains a PARModel on sequential trajectory data
- **`generate_synth_data.py`**: Generates synthetic data using trained CTGAN
- **`generate_par_data.py`**: Generates synthetic data using trained PARModel

### Evaluation and Analysis

- **`evaluate_hybrid.py`**: Evaluates trained BC models across different real/synthetic ratios
- **`plots.py`**: Generates performance comparison plots

## Data Formats

### Expert Trajectories
Stored as `.npz` files containing arrays of (state, action, reward, next_state, done) tuples.

### Synthetic Data
Generated in the same format as expert trajectories for seamless integration into the training pipeline.

### Model Checkpoints
- PPO models: `.zip` files (Stable Baselines3 format)
- Generative models: `.pkl` files (pickle format)
- BC models: `.pt` files (PyTorch state dictionaries)

## Results

The evaluation produces CSV files and plots showing:
- Mean reward ± standard deviation for each real/synthetic data ratio
- Performance comparison across 5 different random seeds
- 20 episodes per seed for robust evaluation

Key findings typically show optimal performance at intermediate mixing ratios (e.g., 50% real + 50% synthetic), demonstrating the value of synthetic data augmentation in behavioral cloning.

## Environment Details

- **Environment**: InvertedPendulum-v5 (Gymnasium)
- **State Space**: 4D continuous (cart position, pole angle, cart velocity, pole velocity)  
- **Action Space**: 1D continuous (force applied to cart)
- **Success Metric**: Episode reward (higher is better)

## Notes

- The project supports both CPU and Apple Silicon MPS acceleration
- Models are trained with dropout regularization to prevent overfitting
- Data normalization and clipping are applied to ensure training stability
- Multiple evaluation seeds ensure statistical significance of results

## Troubleshooting

1. **Memory Issues**: Reduce batch sizes in training scripts
2. **MPS Compatibility**: The code automatically falls back to CPU if MPS is unavailable
3. **Package Versions**: Ensure compatible versions of PyTorch and related packages
4. **Data Generation**: If synthetic data generation fails, check that the generative models are properly trained and saved