"""Give a brain the extra inputs of a later task and keep all it has learned: grow_brain <brain.pt> <task> <out folder>

The new inputs start with no influence, so the brain behaves exactly as before until training changes that.
"""

import sys
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


def widen(table, old, new, fill=0.0):
    """Add columns for the new inputs to any table that has one column per input."""
    if table.ndim == 2 and table.shape[1] == old:
        return torch.cat([table, torch.full((len(table), new), fill, device=table.device)], dim=1)
    return table


def main():
    brain_file, task, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]) / "model_0.pt"
    cfg = load_env_cfg(task, play=True)
    cfg.scene.num_envs = 512
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cuda:0"))
    observations = env.get_observations()

    brain = torch.load(brain_file, map_location="cuda:0", weights_only=False)
    networks = [brain["actor_state_dict"], brain["critic_state_dict"]]  # both see the same things
    old = networks[0]["obs_normalizer._mean"].shape[1]
    new = observations["actor"].shape[1] - old
    for network in networks:
        for name, table in network.items():
            network[name] = widen(table, old, new, 1.0 if name.endswith(("_var", "_std")) else 0.0)
    for memory in brain["optimizer_state_dict"]["state"].values():
        memory.update({name: widen(table, old, new) for name, table in memory.items()})
    brain["iter"] = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(brain, out)

    # Inputs are scaled by their usual average and spread. Measure those for the new ones while the brain works.
    runner = MjlabOnPolicyRunner(env, asdict(load_rl_cfg(task)), device="cuda:0")
    runner.load(str(out), map_location="cuda:0")
    policy, seen = runner.get_inference_policy(device="cuda:0"), []
    with torch.inference_mode():
        for _ in range(env.unwrapped.max_episode_length):
            seen.append(observations["actor"][:, -new:].clone())
            observations = env.step(policy(observations))[0]
    seen = torch.cat(seen)
    for network in networks:
        network["obs_normalizer._mean"][:, -new:] = seen.mean(dim=0)
        network["obs_normalizer._var"][:, -new:] = seen.var(dim=0)
        network["obs_normalizer._std"][:, -new:] = seen.std(dim=0)
    torch.save(brain, out)
    print(f"saved {out}\n{new} new inputs: average {seen.mean(dim=0).tolist()}, spread {seen.std(dim=0).tolist()}")


if __name__ == "__main__":
    main()
