# !/usr/bin/env python
import sys
import os
import socket
import setproctitle
import numpy as np
from pathlib import Path
import torch
import argparse # 新增

parent_dir = os.path.abspath(os.path.join(os.getcwd(), "."))
sys.path.append(parent_dir)

from config import get_config
from envs.env_wrappers import DummyVecEnv

def str2bool(v):
    """帮助解析命令行布尔值的辅助函数"""
    if isinstance(v, bool): return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'): return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'): return False
    else: raise argparse.ArgumentTypeError('Boolean value expected.')

# ... (前面的导入部分保持不变)

def make_train_env(all_args):
    def get_env_fn(rank):
        def init_env():
            from envs.env_continuous import ContinuousActionEnv
            # 将 all_args 传入环境
            env = ContinuousActionEnv(all_args) 
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env
    return DummyVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])

def make_eval_env(all_args):
    def get_env_fn(rank):
        def init_env():
            from envs.env_continuous import ContinuousActionEnv
            env = ContinuousActionEnv(all_args)
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env
    return DummyVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])

# ... (后面 main 函数部分保持不变)
def parse_args(args, parser):
    parser.add_argument("--scenario_name", type=str, default="MyEnv")
    parser.add_argument("--num_landmarks", type=int, default=3)
    parser.add_argument("--num_agents", type=int, default=3)
    
    # ================== 核心消融实验开关 ==================
    parser.add_argument("--use_attention", type=str2bool, default=True, help="是否使用多头注意力机制")
    parser.add_argument("--use_gru", type=str2bool, default=True, help="是否使用GRU处理时序特征")
    parser.add_argument("--use_composite_reward", type=str2bool, default=True, help="是否使用通感+安全综合奖励")
    parser.add_argument("--use_safety_shield", type=str2bool, default=True, help="是否开启底层TTC安全动作屏蔽")
    parser.add_argument("--use_isac_env", type=str2bool, default=True, help="是否处于6G通感复杂背景(产生干扰噪声)")
    # ======================================================

    all_args = parser.parse_known_args(args)[0]
    
    # 将我们自定义的 use_gru 映射到算法底层控制 RNN 的变量上
    all_args.use_recurrent_policy = all_args.use_gru 

    return all_args

def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)

    if all_args.cuda and torch.cuda.is_available():
        print("choose to use gpu...")
        device = torch.device("cuda:0")
        torch.set_num_threads(all_args.n_training_threads)
    else:
        print("choose to use cpu...")
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)

    run_dir = (Path(os.path.split(os.path.dirname(os.path.abspath(__file__)))[0] + "/results")
               / all_args.env_name / all_args.scenario_name / all_args.algorithm_name / all_args.experiment_name)
    if not run_dir.exists(): os.makedirs(str(run_dir))

    #[保留您原有的run_dir自动编号及后续Runner运行逻辑，此处省略多余打印以保持简洁]
    # ... 原有其余代码 ...

    envs = make_train_env(all_args)
    eval_envs = make_eval_env(all_args) if all_args.use_eval else None
    
    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": all_args.num_agents,
        "device": device,
        "run_dir": run_dir,
    }

    if all_args.share_policy:
        from runner.shared.env_runner import EnvRunner as Runner
    else:
        from runner.separated.env_runner import EnvRunner as Runner

    runner = Runner(config)
    runner.run()

    envs.close()
    if all_args.use_eval and eval_envs is not envs:
        eval_envs.close()
    runner.writter.export_scalars_to_json(str(runner.log_dir + "/summary.json"))
    runner.writter.close()

if __name__ == "__main__":
    main(sys.argv[1:])