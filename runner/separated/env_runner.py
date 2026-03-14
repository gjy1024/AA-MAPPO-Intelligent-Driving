import time
import os
import numpy as np
from itertools import chain
import torch
from tensorboardX import SummaryWriter
from utils.util import update_linear_schedule
from runner.separated.base_runner import Runner

def _t2n(x):
    return x.detach().cpu().numpy()

class EnvRunner(Runner):
    def __init__(self, config):
        super(EnvRunner, self).__init__(config)

    def run(self):
        self.warmup()
        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        try:
            for episode in range(episodes):
                if self.use_linear_lr_decay:
                    for agent_id in range(self.num_agents):
                        self.trainer[agent_id].policy.lr_decay(episode, episodes)

                for step in range(self.episode_length):
                    values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect(step)
                    obs, rewards, dones, infos = self.envs.step(actions_env)
                    data = (obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic)
                    self.insert(data)

                self.compute()
                train_infos = self.train()
                total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

                if episode % self.save_interval == 0 or episode == episodes - 1:
                    self.save()

                if episode % self.log_interval == 0:
                    end = time.time()
                    print(f"\n Scenario {self.all_args.scenario_name} Algo {self.algorithm_name} Exp {self.experiment_name} updates {episode}/{episodes}, FPS {int(total_num_steps / (end - start))}.\n")
                    try:
                        avg_step_reward = np.mean([self.buffer[i].rewards for i in range(self.num_agents)])
                        episode_reward = avg_step_reward * self.episode_length
                        print(f"🚀[Training...] Reward: {episode_reward:.2f}")
                        if hasattr(self, 'writter') and self.writter is not None:
                            self.writter.add_scalars('Reward_Curve', {'episode_reward': episode_reward}, total_num_steps)
                    except Exception as e:
                        print(f"⚠️ Log Error: {e}")
                    self.log_train(train_infos, total_num_steps)
        finally:
            # --- 训练结束自动保存最终轨迹图 ---
            print("\n训练结束，正在触发最终轨迹图生成...")
            try:
                # 访问 DummyVecEnv 列表中的第一个 ContinuousActionEnv，再调用其中的 env (EnvCore)
                self.envs.envs[0].env.save_final_trajectory()
                print("Final trajectory saved successfully!")
            except Exception as e:
                print(f"Failed to save final trajectory: {e}")

    # ... (warmup, collect, insert, train, save 等函数保持不变)
    def warmup(self):
        obs = self.envs.reset()
        share_obs = np.array([list(chain(*o)) for o in obs])
        for agent_id in range(self.num_agents):
            if not self.use_centralized_V: share_obs = np.array(list(obs[:, agent_id]))
            self.buffer[agent_id].share_obs[0] = share_obs.copy()
            self.buffer[agent_id].obs[0] = np.array(list(obs[:, agent_id])).copy()

    @torch.no_grad()
    def collect(self, step):
        values, actions, temp_actions_env, action_log_probs, rnn_states, rnn_states_critic = [], [], [], [], [], []
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_rollout()
            value, action, action_log_prob, rnn_state, rnn_state_critic = self.trainer[agent_id].policy.get_actions(
                self.buffer[agent_id].share_obs[step], self.buffer[agent_id].obs[step],
                self.buffer[agent_id].rnn_states[step], self.buffer[agent_id].rnn_states_critic[step],
                self.buffer[agent_id].masks[step])
            values.append(_t2n(value)); actions.append(_t2n(action)); action_log_probs.append(_t2n(action_log_prob))
            rnn_states.append(_t2n(rnn_state)); rnn_states_critic.append(_t2n(rnn_state_critic))
            temp_actions_env.append(_t2n(action))
        return np.array(values).transpose(1,0,2), np.array(actions).transpose(1,0,2), np.array(action_log_probs).transpose(1,0,2), np.array(rnn_states).transpose(1,0,2,3), np.array(rnn_states_critic).transpose(1,0,2,3), np.array(temp_actions_env).transpose(1,0,2)

    def insert(self, data):
        obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic = data
        rnn_states[dones == True] = np.zeros(((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic[dones == True] = np.zeros(((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)
        share_obs = np.array([list(chain(*o)) for o in obs])
        for agent_id in range(self.num_agents):
            if not self.use_centralized_V: share_obs = np.array(list(obs[:, agent_id]))
            self.buffer[agent_id].insert(share_obs, np.array(list(obs[:, agent_id])), rnn_states[:, agent_id], rnn_states_critic[:, agent_id], actions[:, agent_id], action_log_probs[:, agent_id], values[:, agent_id], rewards[:, agent_id], masks[:, agent_id])

    def train(self):
        train_infos = []
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_training()
            train_infos.append(self.trainer[agent_id].train(self.buffer[agent_id]))
            self.buffer[agent_id].after_update()
        return train_infos

    def save(self):
        for agent_id in range(self.num_agents):
            torch.save(self.trainer[agent_id].policy.actor.state_dict(), str(self.save_dir) + f"/actor_agent{agent_id}.pt")
            torch.save(self.trainer[agent_id].policy.critic.state_dict(), str(self.save_dir) + f"/critic_agent{agent_id}.pt")