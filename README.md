# 🚗 Cooperative Trajectory Planning for Complex Mixed Traffic under 6G ISAC

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.10%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **基于时空注意力与双层安全约束的 6G 通感一体化自动驾驶协同决策 (AA-MAPPO)**

This repository contains the official PyTorch implementation of our research on cooperative trajectory planning for Connected and Autonomous Vehicles (CAVs) in mixed traffic environments (with Human-Driven Vehicles, HDVs) under the 6G Integrated Sensing and Communication (ISAC) paradigm.

## 🌟 Core Innovations (核心创新点)

1. **📡 6G ISAC Physical Modeling (通感耦合物理建模)**
   Integrates **Shannon communication capacity** (for V2V data sharing) and **Radar Cramér-Rao Bound (CRB)** (for blind-spot HDV detection) into a unified 2D mixed-traffic environment.
2. **🧠 Spatiotemporal Attention Network (AA-MAPPO)**
   Embeds **GRU** (temporal memory) and **Multi-Head Attention** (spatial focus) into the MAPPO architecture, enabling CAVs to actively filter electromagnetic noise and strictly focus on high-risk HDV targets.
3. **🛡️ Dual-Layer Safety Shield (双层安全约束机制)**
   Combines RL policy with a deterministic **Action Masking** layer based on Kinematic Time-To-Collision (TTC) to actively block dangerous outputs, guaranteeing zero-collisions during both exploration and execution.
4. **🎯 Adaptive Composite Reward (自适应多目标优化)**
   A dense reward function balancing communication data rates, sensing SNR, collision penalties, and driving smoothness, achieving Pareto Optimality.

---

## 📂 File Structure (关键文件结构)

- `train/train.py`: Main entry point for training and ablation configurations.
- `envs/env_core.py`: Core environment simulating 6G ISAC physics, vehicle kinematics, reward computing, and Dual-Layer Safety masking.
- `algorithms/utils/mlp.py`: Neural network definition, containing the crucial `MultiHeadAttention` module.
- `generate_final_plot.py`: Offline evaluation script to generate publication-ready 1x5 comparative trajectory plots.

---

## 🛠️ Installation (环境安装)

1. Create a conda environment:
```bash
conda create -n light_mappo python=3.8
conda activate light_mappo
```

2. Install core dependencies (PyTorch & RL utilities):
```bash
# Please install PyTorch according to your CUDA version
pip install torch torchvision torchaudio
pip install tensorboardX matplotlib numpy gym
```

3. Install `scipy` for trajectory smoothing in visualization:
```bash
pip install scipy -i http://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
```

---

## 🚀 Quick Start & Ablation Studies (如何运行实验)

To validate the contribution of each module, we provide a robust **Leave-One-Out Ablation Study** framework. 
Execute the following commands sequentially to reproduce all 5 experiments.

*(Note: Parameters are tuned for fast convergence using 64 rollout threads and GPU acceleration).*

**Exp 1: Vanilla MAPPO (No innovations)**
```bash
python train/train.py --env_name "MyEnv" --algorithm_name "mappo" --experiment_name "Exp1_Vanilla" --num_env_steps 2000000 --episode_length 200 --n_rollout_threads 32 --n_training_threads 8 --cuda --use_attention False --use_gru False --use_composite_reward False --use_safety_shield False --use_isac_env False
```

**Exp 2: w/o Attention (Information Overload)**
```bash
python train/train.py --env_name "MyEnv" --algorithm_name "rmappo" --experiment_name "Exp2_WO_Attention" --num_env_steps 2000000 --episode_length 200 --n_rollout_threads 32 --n_training_threads 8 --cuda --use_attention False
```

**Exp 3: w/o GRU (Lack of Temporal Memory)**
```bash
python train/train.py --env_name "MyEnv" --algorithm_name "mappo" --experiment_name "Exp3_WO_GRU" --num_env_steps 2000000 --episode_length 200 --n_rollout_threads 32 --n_training_threads 8 --cuda --use_gru False
```

**Exp 4: w/o Composite Reward (Sparse Reward Only)**
```bash
python train/train.py --env_name "MyEnv" --algorithm_name "rmappo" --experiment_name "Exp4_WO_CompReward" --num_env_steps 2000000 --episode_length 200 --n_rollout_threads 32 --n_training_threads 8 --cuda --use_composite_reward False
```

**Exp 5: Ultimate AA-MAPPO (Ours - Full Framework)**
```bash
python train/train.py --env_name "MyEnv" --algorithm_name "rmappo" --experiment_name "Exp5_Ultimate_AAMAPPO" --num_env_steps 2000000 --episode_length 200 --n_rollout_threads 32 --n_training_threads 8 --cuda
```

---

## 📈 Visualization & Results (可视化与结果分析)

### 1. View Training Curves (TensorBoard)
To observe the convergence of the reward, policy ratio (Trust Region bound), and entropy, open a new terminal and run:
```bash
conda activate light_mappo
tensorboard --logdir=results --port=6006
```
Then visit `http://localhost:6006` in your browser.

### 2. Generate Publication-Ready Trajectory Plots
After training (or if you already have the trained `.pt` models in the `results/` folder), run the offline evaluation script to generate smooth, high-quality 2D trajectory comparisons:

```bash
python generate_final_plot.py
```
This will automatically load the weights of the 5 models, run the inference, apply B-spline interpolation for realistic vehicle kinematics, and save a `1x5` comparison image named `Ultimate_Trajectory_Comparison.png` in the root directory.

---

## 📝 Citation
If you find this code or our conceptual framework useful in your research, please consider citing our work (details to be updated upon publication).

## 📄 License
This project is licensed under the MIT License. See the `LICENSE` file for details.