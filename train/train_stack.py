import os
import argparse
import datetime
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import optuna as opt
import panda_gym
from sb3_contrib import RecurrentPPO, TQC
from stable_baselines3 import PPO, HerReplayBuffer
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.evaluation import evaluate_policy

ENV_ID = "PandaStackDense-v3"
param_dir = os.path.join(os.path.curdir, "tuned_params", "RPPO")
def sample_params(trail):
    params = {}
    # Core PPO parameters
    params["learning_rate"] = trail.suggest_loguniform("learning_rate", 1e-5, 1e-3)
    params["n_steps"] = trail.suggest_int("n_steps", 128, 2048)
    params["batch_size"] = trail.suggest_categorical("batch_size", [32, 64, 128, 256])
    params["n_epochs"] = trail.suggest_int("n_epochs", 3, 20)
    
    # Gamma and GAE lambda
    params["gamma"] = trail.suggest_uniform("gamma", 0.9, 0.9999)
    params["gae_lambda"] = trail.suggest_uniform("gae_lambda", 0.9, 0.99)
    
    # Clipping and regularization
    params["clip_range"] = trail.suggest_uniform("clip_range", 0.1, 0.4)
    params["ent_coef"] = trail.suggest_loguniform("ent_coef", 1e-8, 1e-2)
    params["vf_coef"] = trail.suggest_uniform("vf_coef", 0.3, 1.0)
    params["max_grad_norm"] = trail.suggest_uniform("max_grad_norm", 0.3, 1.0)
    
    # Policy kwargs (LSTM specific)
    policy_params = {}
    policy_params["net_arch"] = trail.suggest_categorical("net_arch", [
        [256, 256],
        [512, 512],
        [256, 512, 256],
        [512, 1024, 512]
    ])
    policy_params["lstm_hidden_size"] = trail.suggest_categorical("lstm_hidden_size", [64, 128, 256, 512])
    policy_params["n_lstm_layers"] = trail.suggest_int("n_lstm_layers", 1, 2)
    policy_params["enable_critic_lstm"] = trail.suggest_categorical("enable_critic_lstm", [True, False])
    params["policy_kwargs"] = policy_params
    
    # Optional target_kl for early stopping
    params["target_kl"] = None
    
    print("=========================================")
    print(f"\n\n\n\tTrail Parameters {params}\n\n\n")
    print("=========================================")
    return params


def tunning_env(trail):
    try:
        train_time = 250000
        env = make_vec_env(ENV_ID, n_envs=4)
        env = VecNormalize(env)
        params = sample_params(trail)
        tunning_model = RecurrentPPO(**params,
                                     env=env,
                                     policy="MlpLstmPolicy",
                                     verbose=0
                                     )
        tunning_model.learn(total_timesteps=train_time)
        mean_reward, _ = evaluate_policy(tunning_model, env, n_eval_episodes=50, render=True)
        return mean_reward
    except Exception as ex:
        print("-"*25)
        print("Exception occured.")
        print("-"*25)
        print(ex)
        print("-"*25)

def tune():
    try:
        hyp_tune = opt.create_study(direction="maximize")
        hyp_tune.optimize(tunning_env, n_trials=10, n_jobs=3, show_progress_bar=True, gc_after_trial=True)
        np.save(param_dir, hyp_tune)
    except Exception as ex:
        print("-"*25)
        print("Exception occured.")
        print("-"*25)
        print(ex)
        print("-"*25)

def train():
    pass

def inference():
    pass

def main():
    arg_parse = argparse.ArgumentParser(description="Panda Robot For Stack Task with RPPO")
    cmds = arg_parse.add_subparsers(dest="mode", required=True)
    tune = cmds.add_parser("tune", help="Tunning for best possible parameters.")
    train = cmds.add_parser("train", help="Training model with best parameters.")
    infer = cmds.add_parser("infer", help="Inferencing task with best model.")
    tune.add_argument("--tune", type=bool, default=True)
    train.add_argument("--train", type=bool, default=True)
    infer.add_argument("--infer", type=bool, default=True)
    arg = arg_parse.parse_args()
    if arg.cmds == "tune":
        pass
    elif arg.cmds == "train":
        pass
    elif arg.cmds == "infer":
        pass
    else:
        print("Choose a mode ")
        print("1. tune\n2. train\n3. infer")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("User Interupted")
    finally:
        print("=><="*30)
        print("Ending Environment")
        print("=><="*30)
