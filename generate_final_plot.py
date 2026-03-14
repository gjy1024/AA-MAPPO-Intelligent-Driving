import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline
from pathlib import Path

# 确保能导入您的环境和算法
parent_dir = os.path.abspath(os.path.join(os.getcwd(), "."))
sys.path.append(parent_dir)

from config import get_config
from envs.env_continuous import ContinuousActionEnv
from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy

def run_and_plot():
    # 严格对应您截图和提供的路径与算法名
    experiments =[
        {"name": "Exp1_Vanilla", "algo": "mappo", "att": False, "gru": False, "comp": False, "safe": False, "isac": False},
        {"name": "Exp2_WO_Attention", "algo": "rmappo", "att": False, "gru": True, "comp": True, "safe": True, "isac": True},
        {"name": "Exp3_WO_GRU", "algo": "mappo", "att": True, "gru": False, "comp": True, "safe": True, "isac": True},
        {"name": "Exp4_WO_CompReward", "algo": "rmappo", "att": True, "gru": True, "comp": False, "safe": True, "isac": True},
        {"name": "Exp5_Ultimate_AAMAPPO", "algo": "rmappo", "att": True, "gru": True, "comp": True, "safe": True, "isac": True},
    ]

    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    base_dir = Path("D:/mappoplus")

    for idx, exp in enumerate(experiments):
        print(f"\n========================================")
        print(f"正在加载并推理: {exp['name']} ...")
        
        # 1. 组装对应的配置参数
        parser = get_config()
        parser.add_argument("--use_attention", type=bool, default=True)
        parser.add_argument("--use_gru", type=bool, default=True)
        parser.add_argument("--use_composite_reward", type=bool, default=True)
        parser.add_argument("--use_safety_shield", type=bool, default=True)
        parser.add_argument("--use_isac_env", type=bool, default=True)
        args = parser.parse_known_args([])[0]
        
        args.use_attention = exp['att']
        args.use_gru = exp['gru']
        args.use_recurrent_policy = exp['gru']
        args.use_composite_reward = exp['comp']
        args.use_safety_shield = exp['safe']
        args.use_isac_env = exp['isac']
        args.use_centralized_V = True
        
        # 2. 初始化环境
        env = ContinuousActionEnv(args)
        obs = env.reset()
        
        # 3. 严格匹配您提供的路径 (去掉了 run1)
        # 例如: D:\mappoplus\results\MyEnv\MyEnv\mappo\Exp1_Vanilla\models
        model_dir = base_dir / "results" / "MyEnv" / "MyEnv" / exp['algo'] / exp['name'] / "models"
        
        policies =[]
        for i in range(env.num_agent):
            share_obs_space = env.share_observation_space[i] if args.use_centralized_V else env.observation_space[i]
            po = RMAPPOPolicy(args, env.observation_space[i], share_obs_space, env.action_space[i], device=torch.device("cpu"))
            
            model_path = model_dir / f"actor_agent{i}.pt"
            model_path_str = str(model_path.resolve())
            
            if model_path.exists():
                try:
                    po.actor.load_state_dict(torch.load(model_path_str, map_location="cpu"))
                    print(f"  [成功] 加载权重: actor_agent{i}.pt") 
                except Exception as e:
                     print(f"  [错误] 读取失败: {e}")
            else:
                print(f"  [警告] 找不到路径: {model_path_str}")
            policies.append(po)
            
        # 4. 运行 200 步物理仿真
        rnn_states = np.zeros((env.num_agent, 1, args.recurrent_N, args.hidden_size), dtype=np.float32)
        masks = np.ones((env.num_agent, 1, 1), dtype=np.float32)
        
        for step in range(env.env.max_steps):
            actions =[]
            for i in range(env.num_agent):
                obs_tensor = torch.tensor(obs[i]).unsqueeze(0).float()
                rnn_tensor = torch.tensor(rnn_states[i])
                mask_tensor = torch.tensor(masks[i])
                
                # 推理动作
                action, rnn_state = policies[i].act(obs_tensor, rnn_tensor, mask_tensor, deterministic=True)
                
                actions.append(action.squeeze(0).detach().numpy())
                rnn_states[i] = rnn_state.detach().numpy()
                
            obs, _, _, _ = env.step(np.array(actions))
            
        # 5. 高级绘图逻辑
        ax = axes[idx]
        hist = np.array(env.env.history_agents) 
        users = env.env.users_pos
        colors =['#E63946', '#457B9D', '#2A9D8F'] 
        
        ax.axhline(25, color='gray', linestyle=':', alpha=0.5)
        ax.axhline(75, color='gray', linestyle=':', alpha=0.5)
        
        for i in range(env.num_agent):
            x, y = hist[:, i, 0], hist[:, i, 1]
            try:
                t = np.arange(len(x))
                t_new = np.linspace(0, len(x)-1, 300)
                spl_x = make_interp_spline(t, x, k=3)(t_new)
                spl_y = make_interp_spline(t, y, k=3)(t_new)
                ax.plot(spl_x, spl_y, color=colors[i], alpha=0.8, linewidth=2, label=f'CAV {i+1}' if idx==0 else "")
            except Exception:
                ax.plot(x, y, color=colors[i], alpha=0.8, linewidth=2)
            
            ax.scatter(hist[-1, i, 0], hist[-1, i, 1], marker='s', color=colors[i], s=80)
            
        for j in range(len(users)):
            ax.scatter(users[j,0], users[j,1], marker='X', color='black', s=150, zorder=5, label='HDV' if idx==0 and j==0 else "")
            
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        
        # 整理标题，让它在PPT里更好看
        title_str = exp['name'].replace("Exp1_", "").replace("Exp2_", "").replace("Exp3_", "").replace("Exp4_", "").replace("Exp5_", "")
        ax.set_title(title_str.replace("_", " "), fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.set_ylabel("Lateral Position (m)", fontsize=12)
            ax.legend(loc='upper right')
        ax.set_xlabel("Longitudinal (m)", fontsize=12)

    plt.tight_layout()
    save_path = base_dir / "Ultimate_Trajectory_Comparison.png"
    plt.savefig(str(save_path), dpi=300)
    print(f"\n✅ 完美！五组对比轨迹图已成功保存在: {save_path}")

if __name__ == "__main__":
    run_and_plot()