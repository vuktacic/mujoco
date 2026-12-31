"""Record a saved brain doing the reach task: clip [round]. Newest by default."""

import subprocess
import sys
from dataclasses import asdict

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from PIL import Image, ImageDraw, ImageFont

from mjsims.preview import RUNS, round_of
from mjsims.reach_env import HAND, closeness, inside, reach_env_cfg, reach_rl_cfg, table_push

ATTEMPTS, ARMS, SIZE = 3, 64, 640  # the clip shows one arm, the statistics use all of them


def main():
    saved = {round_of(f): f for f in sorted(RUNS.glob("*"))[-1].glob("model_*.pt")}
    chosen = int(sys.argv[1]) if len(sys.argv) > 1 else max(saved)

    cfg = reach_env_cfg(play=True)
    cfg.scene.num_envs = ARMS
    cfg.viewer.width = cfg.viewer.height = SIZE
    cfg.viewer.max_extra_envs = 0
    cfg.viewer.enable_reflections = cfg.viewer.enable_shadows = False  # both are slow to draw
    env = ManagerBasedRlEnv(cfg, device="cuda:0", render_mode="rgb_array")
    wrapped = RslRlVecEnvWrapper(env)
    runner = MjlabOnPolicyRunner(wrapped, asdict(reach_rl_cfg()), device="cuda:0")
    runner.load(str(saved[chosen]), load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")

    camera = env._offline_renderer._cam
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = env.scene.env_origins[0].cpu().numpy() + [0.17, 0, 0.07]
    camera.distance, camera.azimuth, camera.elevation = 0.75, 130, -22

    out = RUNS.parents[2] / f"out/reach_round_{chosen}.mp4"
    video = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{SIZE}x{SIZE}",
         "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)
    font = ImageFont.load_default(size=26)

    HAND.resolve(env.scene)
    steps = env.max_episode_length
    scores, moves, speeds, pushes = [], [], [], []
    obs = wrapped.get_observations()
    with torch.inference_mode():
        for step in range(ATTEMPTS * steps):
            action = policy(obs)
            obs = wrapped.step(action)[0]
            near, within = closeness(env, HAND), inside(env, HAND)
            scores.append(near + within)
            pushes.append(table_push(env).clone())
            moves.append(action.clamp(-1, 1).clone())
            speeds.append(env.scene["robot"].data.joint_vel[:, :5].abs().mean(dim=1).clone())
            if step % 2 == 0:  # 25 frames for every 50 decisions a second
                frame = Image.fromarray(env.render())
                ImageDraw.Draw(frame).text(
                    (16, 12), f"round {chosen}   attempt {step // steps + 1}\nscore {near[0] + within[0]:.2f} / 2\n"
                    f"table push {pushes[-1][0]:.0f} N",
                    font=font, fill="white")
                video.stdin.write(np.asarray(frame).tobytes())
    video.stdin.close()
    video.wait()

    # Drop each attempt's final step, which already shows the next attempt.
    score = torch.stack(scores).reshape(ATTEMPTS, steps, ARMS)[:, :-1]
    move = torch.stack(moves).reshape(ATTEMPTS, steps, ARMS, 5)[:, :-1]
    speed = torch.stack(speeds).reshape(ATTEMPTS, steps, ARMS)[:, :-1]
    push = torch.stack(pushes).reshape(ATTEMPTS, steps, ARMS)[:, :-1]
    final = score[:, -25:].mean(dim=1)
    there = score > 1.5
    first = torch.where(there.any(1), there.float().argmax(1) / 50, torch.nan)
    print(f"round {chosen}, {ATTEMPTS * ARMS} attempts")
    print(f"score in last half second: mean {final.mean():.2f}, worst {final.min():.2f}, above 1.5: {(final > 1.5).float().mean():.0%}")
    print(f"time to pass 1.5: median {first.nanmedian():.2f} s")
    print(f"while holding, last second: command changes by {move[:, -50:].diff(dim=1).abs().mean():.2f} of full range 1 per decision, "
          f"joints move {np.degrees(speed[:, -50:].mean().item()):.1f} deg/s")
    held = push[:, -50:]
    print(f"table push while holding: mean {held.mean():.1f} N, worst attempt {held.mean(dim=1).max():.1f} N, "
          f"touching {(held > 0.5).float().mean():.0%} of the time; hardest hit in an attempt: median {push.amax(dim=1).median():.0f} N")
    print(f"clip: {out}")
    env.close()


if __name__ == "__main__":
    main()
