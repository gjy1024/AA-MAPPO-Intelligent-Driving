import numpy as np
import math
import os
import matplotlib
import threading
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

class EnvCore(object):
    def __init__(self, args=None):
        self.args = args
        self.agent_num = 3  
        self.user_num = 2   
        self.obs_dim = 16 
        self.action_dim = 2 
        self.map_size = 100.0
        self.max_speed = 5.0
        self.power_tx = 10.0   
        self.noise_power = 0.1 
        self.safe_dist = 2.0   
        self.max_steps = 200   
        self.render_lock = threading.Lock()

        if not getattr(args, 'use_attention', True) and not getattr(args, 'use_gru', True) and not getattr(args, 'use_safety_shield', True):
            self.exp_name = "Exp1_Vanilla_MAPPO"
        elif not getattr(args, 'use_attention', True):
            self.exp_name = "Exp2_WO_Attention"
        elif not getattr(args, 'use_gru', True):
            self.exp_name = "Exp3_WO_GRU"
        elif not getattr(args, 'use_composite_reward', True):
            self.exp_name = "Exp4_WO_CompReward"
        else:
            self.exp_name = "Exp5_Ultimate_AAMAPPO"
            
        self.save_img_dir = f"D:/mappoplus/Results_TRAJ_{self.exp_name}"
        if not os.path.exists(self.save_img_dir):
            os.makedirs(self.save_img_dir, exist_ok=True)

    def reset(self):
        self.step_count = 0
        self.agents_pos = np.random.uniform(10, self.map_size - 10, (self.agent_num, 2))
        self.agents_v = np.zeros((self.agent_num, 2))
        self.users_pos = np.random.uniform(20, self.map_size - 20, (self.user_num, 2))
        self.history_agents = [self.agents_pos.copy()]
        return self.get_obs()

    def step(self, actions):
        self.step_count += 1
        actions = np.array(actions) 
        if getattr(self.args, 'use_safety_shield', True):
            for i in range(self.agent_num):
                for k in range(self.agent_num):
                    if i != k:
                        dist = np.linalg.norm(self.agents_pos[i] - self.agents_pos[k])
                        rel_v = np.linalg.norm(self.agents_v[i] - self.agents_v[k])
                        if rel_v > 0.5: 
                            ttc = dist / rel_v
                            if ttc < 1.5:
                                actions[i] = - (self.agents_v[i] / (np.linalg.norm(self.agents_v[i])+1e-5)) * 1.0 
        for i in range(self.agent_num):
            self.agents_v[i] += actions[i] * 1.0 
            speed = np.linalg.norm(self.agents_v[i])
            if speed > self.max_speed:
                self.agents_v[i] = (self.agents_v[i] / speed) * self.max_speed
            self.agents_pos[i] += self.agents_v[i] * 0.1 
            self.agents_pos[i] = np.clip(self.agents_pos[i], 0, self.map_size)
        self.history_agents.append(self.agents_pos.copy())
        rewards = []
        for i in range(self.agent_num):
            if getattr(self.args, 'use_composite_reward', True):
                reward_i = 0.0
                for j in range(self.user_num):
                    dist = np.linalg.norm(self.agents_pos[i] - self.users_pos[j]) + 1e-3
                    reward_i += 0.5 * math.log2(1 + (self.power_tx / (dist**2) / self.noise_power))
                    reward_i += 100.0 * (self.power_tx / (dist**4))
                reward_i += 0.1 * np.linalg.norm(self.agents_v[i])
                for k in range(self.agent_num):
                    if i != k and np.linalg.norm(self.agents_pos[i] - self.agents_pos[k]) < self.safe_dist:
                        reward_i -= 20.0 
            else:
                reward_i = 0.1 
                for k in range(self.agent_num):
                    if i != k and np.linalg.norm(self.agents_pos[i] - self.agents_pos[k]) < self.safe_dist:
                        reward_i -= 20.0
            rewards.append([reward_i]) 
        return self.get_obs(), rewards, [self.step_count >= self.max_steps] * self.agent_num, [{"rew": 0}] * self.agent_num

    def get_obs(self):
        obs = []
        for i in range(self.agent_num):
            ob_i = list(self.agents_pos[i]) + list(self.agents_v[i]) 
            for k in range(self.agent_num):
                if i != k: ob_i += list(self.agents_pos[k])
            for j in range(self.user_num): 
                ob_i += list(self.users_pos[j])
            if getattr(self.args, 'use_isac_env', True):
                noise_range = self.map_size if getattr(self.args, 'use_attention', True) else self.map_size * 2
                noise = np.random.uniform(0, noise_range, 4).tolist()
            else:
                noise = [0.0, 0.0, 0.0, 0.0]
            ob_i += noise
            obs.append(np.array(ob_i))
        return np.array(obs)

    def save_final_trajectory(self):
        with self.render_lock:
            try:
                plt.figure(figsize=(8, 8))
                hist_a = np.array(self.history_agents) 
                colors = ['#d62728', '#1f77b4', '#2ca02c'] 
                for i in range(self.agent_num):
                    plt.plot(hist_a[:, i, 0], hist_a[:, i, 1], color=colors[i], alpha=0.5, linestyle='--')
                    plt.scatter(hist_a[-1, i, 0], hist_a[-1, i, 1], marker='^', color=colors[i], s=150, label=f'UAV{i+1}')
                for j in range(self.user_num):
                    plt.scatter(self.users_pos[j,0], self.users_pos[j,1], marker='*', color='#ff7f0e', s=250, label=f'UE{j+1}')
                plt.xlim(0, self.map_size); plt.ylim(0, self.map_size)
                plt.title(f"Final Trajectory: {self.exp_name}")
                plt.grid(True)
                plt.savefig(os.path.join(self.save_img_dir, "Final_Result.png").replace("\\", "/"), dpi=300)
                plt.close()
            except Exception as e:
                print(f"绘图出错: {e}")