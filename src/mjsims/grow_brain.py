"""Give a lift brain the carry task's extra inputs and keep all it has learned: grow_brain <lift brain.pt>

The new inputs start with no influence, so the brain behaves exactly as before until training changes that.
"""

import sys
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

OUT = Path(__file__).parents[2] / "logs/rsl_rl/carry/0_from_lift/model_0.pt"
OLD_INPUTS, NEW_INPUTS = 27, 3


def widen(table, fill=0.0):
    """Add columns for the new inputs to any table that has one column per input."""
    if table.ndim == 2 and table.shape[1] == OLD_INPUTS:
        return torch.cat([table, torch.full((len(table), NEW_INPUTS), fill, device=table.device)], dim=1)
    return table


def main():
    brain = torch.load(sys.argv[1], map_location="cuda:0", weights_only=False)
    networks = [brain["actor_state_dict"], brain["critic_state_dict"]]
    for network in networks:
        for name, table in network.items():
            network[name] = widen(table, 1.0 if name.endswith(("_var", "_std")) else 0.0)
    for memory in brain["optimizer_state_dict"]["state"].values():
        memory.update({name: widen(table) for name, table in memory.items()})
    brain["iter"] = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(brain, OUT)

    # Inputs are scaled by their usual average and spread. Measure those for the new ones while the brain works.
    cfg = load_env_cfg("Mjsims-Carry", play=True)
    cfg.scene.num_envs = 512
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cuda:0"))
    runner = MjlabOnPolicyRunner(env, asdict(load_rl_cfg("Mjsims-Carry")), device="cuda:0")
    runner.load(str(OUT), map_location="cuda:0")
    policy, seen = runner.get_inference_policy(device="cuda:0"), []
    observations = env.get_observations()
    with torch.inference_mode():
        for _ in range(env.unwrapped.max_episode_length):
            seen.append(observations["actor"][:, -NEW_INPUTS:].clone())
            observations = env.step(policy(observations))[0]
    seen = torch.cat(seen)
    for network in networks:
        network["obs_normalizer._mean"][:, -NEW_INPUTS:] = seen.mean(dim=0)
        network["obs_normalizer._var"][:, -NEW_INPUTS:] = seen.var(dim=0)
        network["obs_normalizer._std"][:, -NEW_INPUTS:] = seen.std(dim=0)
    torch.save(brain, OUT)
    print(f"saved {OUT}\nnew inputs: average {seen.mean(dim=0).tolist()}, spread {seen.std(dim=0).tolist()}")


if __name__ == "__main__":
    main()
