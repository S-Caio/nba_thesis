
import numpy as np
import pandas as pd
import os
import time
from training_utils.nn import FreeAgencyParamModel
from training_utils.evaluate_and_log_policy import evaluate_and_log_policy

from ray.rllib.core.rl_module.rl_module import RLModuleSpec


from free_agency.env_parallel import FreeAgencyEnv
from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env
import psutil, os
import ray

# Register model

if __name__ == "__main__":
    ITER = 10_000

    # Give Ray only the cores SLURM allocated: by default it sees every core on the node and starts one idle
    # worker per core (~45 MB each, ~12 GB on a 256-core node). No dashboard (~1 GB).
    ray.init(num_cpus=len(os.sched_getaffinity(0)), include_dashboard=False)

    # 2026-12-15: structural parameters drawn from the prior at every reset and observed by the policy
    ENV_KWARGS = dict(persist_params=False, observe_params=True)
    # Evaluation at the fixed default parameters (ParameterHolder()), still observed, so runs stay comparable
    EVAL_ENV_KWARGS = dict(persist_params=True, observe_params=True)

    def env_creator(config):
        return ParallelPettingZooEnv(FreeAgencyEnv(**ENV_KWARGS))

    register_env("free_agency_v1", env_creator)

    env = FreeAgencyEnv(**ENV_KWARGS)
    print(f"The params are: kappa wins = {env.parameters.kappa_wins}, playoff bonus = {env.parameters.playoff_bonus}, tax multiplier = {env.parameters.tax_multiplier}")

    process = psutil.Process(os.getpid())
    print(process.memory_info().rss / 1024**3)

    sample_env = ParallelPettingZooEnv(FreeAgencyEnv(**ENV_KWARGS))
    obs_space = sample_env.observation_space["team_0"]
    act_space = sample_env.action_space["team_0"]

    # print(f"OBS SPACE: {obs_space}")

    config = (
        PPOConfig()
        .api_stack(enable_rl_module_and_learner=True, enable_env_runner_and_connector_v2=True)
        .environment("free_agency_v1")
        .framework("torch")
        .learners(num_learners=1, num_gpus_per_learner=1)
        .multi_agent(
            policies={"shared_policy"},
            policy_mapping_fn=lambda agent_id, episode, **kw: "shared_policy",
        )
        .rl_module(rl_module_spec=RLModuleSpec(module_class=FreeAgencyParamModel))
        .training(
            train_batch_size_per_learner=600,   # 600 env_steps * 30 teams = 18,000 agent transitions
            minibatch_size=512,                 # 4x lower peak RAM/VRAM during backprop
            num_epochs=4,
            gamma=0.997,
        )
        .experimental(_disable_preprocessor_api=True)
        .env_runners(
            num_env_runners=6,
            num_cpus_per_env_runner=1,
            rollout_fragment_length=100,        # 6 workers * 100 = 600 env_steps per iter!
            sample_timeout_s=300.0,
        )
    )

    cfg = config.to_dict()

    print(f"Train batch size = {cfg['train_batch_size']}")
    print(f"Rollout fragment length = {cfg["rollout_fragment_length"]}")
    print(f"Minibatch size: {cfg.get("minibatch_size")}")

    algo = config.build_algo()
    process = psutil.Process(os.getpid())
    print(process.memory_info().rss / 1024**3)

    log_file = "free_agency_env_win_pct.csv"
    print("Training has started!")
    start_time = time.time()

    for i in range(ITER):
        print(f"Training in iteration {i}")
        start_time_iter = time.time()
        print("Calling algo.train()")
        result = algo.train()
        print("Returned from algo.train()")

        print("Result:")
        print(result)

        # Safely pull env_runners dict if present, falling back to top-level result
        metrics_source = result.get("env_runners", result)

        # Extract episode metrics (populates once episodes start completing)
        # ep_reward_mean = metrics_source.get("episode_reward_mean", np.nan)
        ep_reward_mean = metrics_source.get(
        "episode_return_mean", metrics_source.get("episode_reward_mean", np.nan)
        )
        ep_len_mean = metrics_source.get("episode_len_mean", np.nan)
        
        # Extract completed episode count across versions
        ep_count = metrics_source.get("num_episodes", metrics_source.get("episodes_this_iter", 0))

        # Extract multi-agent policy specific reward
        policy_rewards = metrics_source.get("policy_reward_mean", result.get("policy_reward_mean", {}))
        shared_policy_reward = policy_rewards.get("shared_policy", np.nan)

        print(
            f"iter {i}: episode_reward_mean={ep_reward_mean:.2f} "
            f"(over {ep_count} completed episodes, avg len: {ep_len_mean}) | "
            f"shared_policy_reward={shared_policy_reward:.2f}"
        )

        
        end_time_iter = time.time()
        print(f"Time for iteration: {end_time_iter - start_time_iter}")
        
        if i % 200 == 0:
            print(f"Running 10-season evaluation episode...")
            eval_metrics = evaluate_and_log_policy(algo, n_seasons=10, csv_path = "free_agency_env_win_pct_param.csv", iteration = i,
                                                   env_kwargs = EVAL_ENV_KWARGS)

        if i % 100 == 0:
            # periodic_path = algo.save(checkpoint_dir="./rllib_checkpoints/periodic")
            path = os.path.abspath("./rllib_checkpoints/saves_param")
            periodic_path = algo.save_to_path(path)
            print(f"Periodic checkpoint saved at: {periodic_path}")

        process = psutil.Process(os.getpid())
        print("Memory info: ", process.memory_info().rss / 1024**3)
        
    final_path = algo.save(checkpoint_dir="./rllib_checkpoints/final_param")
    print(f"\n Training complete! Final model saved to: {final_path}")
    end_time = time.time()
    print(f"Training for {ITER} iterations took {end_time - start_time}")

