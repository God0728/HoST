import sys
from legged_gym import LEGGED_GYM_ROOT_DIR
import os

import isaacgym
from legged_gym.envs import *
from legged_gym.utils import get_args, task_registry

import torch
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    raise ImportError("Please install onnxruntime: pip install onnxruntime-gpu  (or onnxruntime for CPU)")


def play(args):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = min(env_cfg.env.num_envs, 100)
    env_cfg.terrain.num_rows = 4
    env_cfg.terrain.num_cols = 4
    env_cfg.terrain.curriculum = False
    env_cfg.noise.add_noise = False
    env_cfg.control.action_scale = 0.3
    env_cfg.curriculum.pull_force = False
    env_cfg.env.test = True

    # prepare environment
    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    obs = env.get_observations()

    # load ONNX model
    onnx_path = args.checkpoint_path
    if onnx_path is None or not onnx_path.endswith('.onnx'):
        raise ValueError("Please provide an ONNX model path via --checkpoint_path /path/to/model.onnx")

    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(onnx_path, providers=providers)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print(f"ONNX model loaded: {onnx_path}")
    print(f"  Input:  {input_name}, shape={session.get_inputs()[0].shape}, dtype={session.get_inputs()[0].type}")
    print(f"  Output: {output_name}, shape={session.get_outputs()[0].shape}, dtype={session.get_outputs()[0].type}")

    for i in range(10 * int(env.max_episode_length)):
        env.gym.fetch_results(env.sim, True)

        # run ONNX inference
        obs_np = obs.detach().cpu().numpy().astype(np.float32)
        actions_np = session.run([output_name], {input_name: obs_np})[0]
        actions = torch.from_numpy(actions_np).to(env.device)

        obs, _, rews, dones, infos = env.step(actions)


if __name__ == '__main__':
    args = get_args()
    play(args)
