"""Record a saved brain doing its task: clip [round]. Newest by default."""

import subprocess
import sys
from dataclasses import asdict

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from PIL import Image, ImageDraw, ImageFont

from mjsims.carry_env import distance_to_zone, stack_blocks, standing
from mjsims.lift_env import height, held, tilt
from mjsims.preview import RUNS, TASKS, pick_brain
from mjsims.reach_env import HAND, closeness, inside, table_push

ATTEMPTS, ARMS, SIZE = 3, 64, 640  # the clip shows one arm, the statistics use all of them


def main():
    kind, chosen, brain = pick_brain()
    carrying = kind == "carry"
    lifting = carrying or kind == "lift"

    cfg = load_env_cfg(TASKS[kind], play=True)
    cfg.scene.num_envs = ARMS
    cfg.viewer.width = cfg.viewer.height = SIZE
    cfg.viewer.max_extra_envs = 0
    cfg.viewer.enable_reflections = cfg.viewer.enable_shadows = False  # both are slow to draw
    env = ManagerBasedRlEnv(cfg, device="cuda:0", render_mode="rgb_array")
    wrapped = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(wrapped, asdict(load_rl_cfg(TASKS[kind])), device="cuda:0")
    runner.load(str(brain), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")

    camera = env._offline_renderer._cam
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = env.scene.env_origins[0].cpu().numpy() + [0.08, 0, 0.1]
    camera.distance, camera.azimuth, camera.elevation = 1.15, 150, -30

    out = RUNS.parents[1] / f"out/{kind}_round_{chosen}.mp4"
    video = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
         "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)
    font = ImageFont.load_default(size=26)

    HAND.resolve(env.scene)
    steps = env.max_episode_length
    scores, moves, speeds, pushes, lifts, carries = [], [], [], [], [], []
    obs = wrapped.get_observations()
    with torch.inference_mode():
        for step in range(ATTEMPTS * steps):
            action = policy(obs)
            obs = wrapped.step(action)[0]
            near, within = closeness(env, HAND), inside(env, HAND)
            scores.append(near + within)
            pushes.append(table_push(env).clone())
            moves.append(action.clamp(-1, 1).clone())
            if lifting:
                lifts.append(torch.stack([height(env) * 100, held(env).float(), tilt(env)]))
                info = (f"block {lifts[-1][0, 0]:.1f} cm up, {'held' if lifts[-1][1, 0] else 'not held'}, "
                        f"tilt {lifts[-1][2, 0]:.0f} deg")
                if carrying:
                    carries.append(torch.stack([distance_to_zone(env) * 100, standing(env).float(), stack_blocks(env).float()]))
                    info += (f"\n{carries[-1][0, 0]:.1f} cm from the volume, "
                             f"stack {'standing' if carries[-1][1, 0] else 'FALLEN'}")
            else:
                info = f"score {near[0] + within[0]:.2f} / 2"
            speeds.append(env.scene["robot"].data.joint_vel[:, :5].abs().mean(dim=1).clone())
            if step % 2 == 0:  # 25 frames for every 50 decisions a second
                frame = Image.fromarray(env.render())
                ImageDraw.Draw(frame).text(
                    (16, 12), f"round {chosen}   attempt {step // steps + 1}\n{info}\n"
                    f"table push {pushes[-1][0]:.0f} N",
                    font=font, fill="white")
                video.stdin.write(np.asarray(frame).tobytes())
    video.stdin.close()
    video.wait()

    # Drop each attempt's final step, which already shows the next attempt.
    score = torch.stack(scores).reshape(ATTEMPTS, steps, ARMS)[:, :-1]
    move = torch.stack(moves).reshape(ATTEMPTS, steps, ARMS, -1)[:, :-1]
    speed = torch.stack(speeds).reshape(ATTEMPTS, steps, ARMS)[:, :-1]
    push = torch.stack(pushes).reshape(ATTEMPTS, steps, ARMS)[:, :-1]
    final = score[:, -25:].mean(dim=1)
    there = score > 1.5
    first = torch.where(there.any(1), there.float().argmax(1) / 50, torch.nan)
    print(f"round {chosen}, {ATTEMPTS * ARMS} attempts")
    if lifting:
        up, grip, lean = torch.stack(lifts).reshape(ATTEMPTS, steps, 3, ARMS)[:, :-1].unbind(dim=2)
        lifted = (up > 3) & (grip > 0)
        done = lifted[:, -25:].all(dim=1)
        when = torch.where(lifted.any(1), lifted.float().argmax(1) / 50, torch.nan)
        print(f"held over 3 cm up for the whole last half second: {done.float().mean():.1%}")
        print(f"of those: height median {up[:, -25:].mean(1)[done].median():.1f} cm, tilt median {lean[:, -25:].mean(1)[done].median():.0f} deg")
        print(f"time to lift: median {when.nanmedian():.2f} s")
        if carrying:
            away, stands, blocks = torch.stack(carries).reshape(ATTEMPTS, steps, 3, ARMS)[:, :-1].unbind(dim=2)
            placed = ((away < 0.1) & (stands > 0) & (grip > 0))[:, -25:].all(dim=1)
            print(f"held in the volume over a standing stack for the whole last half second: {placed.float().mean():.1%} ("
                  + ", ".join(f"{n} high: {placed[blocks[:, -1] == n].float().mean():.0%}" for n in (1, 2, 3))
                  + f"); stack still standing: {stands[:, -1].mean():.1%}")
    else:
        print(f"score in last half second: mean {final.mean():.2f}, worst {final.min():.2f}, above 1.5: {(final > 1.5).float().mean():.0%}")
        print(f"time to pass 1.5: median {first.nanmedian():.2f} s")
    print(f"while holding, last second: command changes by {move[:, -50:].diff(dim=1).abs().mean():.2f} of full range 1 per decision, "
          f"joints move {np.degrees(speed[:, -50:].mean().item()):.1f} deg/s")
    holding = push[:, -50:]
    print(f"table push while holding: mean {holding.mean():.1f} N, worst attempt {holding.mean(dim=1).max():.1f} N, "
          f"touching {(holding > 0.5).float().mean():.0%} of the time; hardest hit in an attempt: median {push.amax(dim=1).median():.0f} N")
    print(f"clip: {out}")
    env.close()


if __name__ == "__main__":
    main()
