import argparse
import json
import joblib
from pathlib import Path

import numpy as np
import panda_gym  # Registers Panda environments.
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

ROOT = Path(__file__).resolve().parent.parent
ENV_ID = "PandaStackDense-v3"
DEFAULT_PARAMS = (
    ROOT / "params" / "PPO_PandaStackDense-v3_20261129_163619_787012.npz"
)
DEFAULT_MODEL = ROOT / "trained_models" / "panda_stack_ppo.pickle"


def load_best_params(path):
    with np.load(path, allow_pickle=False) as archive:
        algorithm = str(archive["algorithm"].item())
        env_id = str(archive["env_id"].item())
        if algorithm != "PPO" or env_id != ENV_ID:
            raise ValueError(
                f"Expected PPO parameters for {ENV_ID}, got {algorithm} for {env_id}"
            )
        params = json.loads(str(archive["best_params"].item()))
    return params


def normalization_path(model_path):
    return model_path.with_name(model_path.name + ".vecnormalize.pkl")


def train(params_path, model_path, timesteps):
    if model_path.suffix not in [".zip", ".pickle"]:
        raise ValueError("The model path must end in .zip or .pickle")
    if model_path.exists():
        raise FileExistsError(f"Model already exists: {model_path}")
    stats_path = normalization_path(model_path)
    if stats_path.exists():
        raise FileExistsError(f"Normalization statistics already exist: {stats_path}")
    params = load_best_params(params_path)
    env = VecNormalize(
        make_vec_env(ENV_ID, n_envs=5), norm_obs=True, norm_reward=False
    )
    try:
        model = PPO(
            "MultiInputPolicy",
            env,
            **params,
            verbose=1,
            device="auto",
        )
        model.learn(total_timesteps=timesteps)
        model_path.parent.mkdir(parents=True, exist_ok=True)

        env.save(str(stats_path))
        if model_path.suffix == ".pickle":
            model.env = None
            model.save(str(model_path))
            # joblib.dump(model, model_path)

        print(f"Saved trained model to {model_path}")
        print(f"Saved normalization statistics to {stats_path}")
    finally:
        env.close()


def infer(model_path, episodes, render):
    base_env = make_vec_env(
        ENV_ID, n_envs=1,
        env_kwargs={"render_mode": "human" if render else "rgb_array"},
    )
    try:
        env = VecNormalize.load(str(normalization_path(model_path)), base_env)
    except Exception:
        base_env.close()
        raise
    env.training = False
    env.norm_reward = False
    try:
        if model_path.suffix == ".pickle":
            model = joblib.load(model_path)
        else:
            model = PPO.load(str(model_path), env=env, device="auto")

        for episode in range(episodes):
            observation = env.reset()
            done = False
            total_reward = 0.0
            while not done:
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, dones, infos = env.step(action)
                done = bool(dones[0])
                total_reward += float(reward[0])
                if render:
                    env.render()
            print(
                f"Episode {episode + 1}: reward={total_reward:.3f}, "
                f"success={infos[0].get('is_success', 'unknown')}"
            )
    finally:
        env.close()


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description="Train or run a Panda Stack PPO model.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train using saved best-trial parameters")
    training.add_argument("--params", type=Path, default=DEFAULT_PARAMS)
    training.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    training.add_argument("--timesteps", type=positive_int, default=150_000)
    inference = commands.add_parser("infer", help="Run a trained model")
    inference.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    inference.add_argument("--episodes", type=positive_int, default=5)
    inference.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        train(args.params, args.model, args.timesteps)
    else:
        infer(args.model, args.episodes, not args.no_render)


if __name__ == "__main__":
    main()