"""Record multi-shot rally returns in the ``play`` package (S5e offline motor self-play).

Two full combo policies (``--model0`` on side 0, ``--model1`` on side 1) play closed-loop rallies.
For every non-opening shot (``all_hits >= 1`` before the hit, i.e. 2nd+ shot of the rally) hit by
either side, we snapshot the shuttle position and velocity one control step after the hit (when the
court has not immediately resolved as a fault).

Shots hit by side 1 (flying towards side 0, ``vx < 0``) are already in side 0's (receiver) env-local
frame. Shots hit by side 0 (flying towards side 1, ``vx > 0``) are mirrored across ``(-1, -1, 1)``
into the canonical receiver frame, doubling the collection rate and symmetrizing both sides.

Before saving, we filter to balls that clear the net (``net_z >= 1.55``) and land inside the receiver's
singles court (``-6.70 <= x <= 0``, ``|y| <= 2.59``) using ``simulate_flight``, so the saved ``pos``
and ``vel`` tensors drop straight into ``core.table_from_serves_v4``.
"""

import argparse
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--play_root", required=True)
parser.add_argument("--model0", required=True)
parser.add_argument("--model1", required=True)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--returns", type=int, default=4000, help="target number of kept in-court 2nd+ returns")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max_sim_s", type=float, default=600.0)
parser.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import badmintonlab_game  # noqa: E402
import badmintonlab_game.tasks  # noqa: E402,F401

assert args.play_root.replace("\\", "/").lower() in badmintonlab_game.__file__.replace("\\", "/").lower(), badmintonlab_game.__file__


def filter_in_court(pos: torch.Tensor, vel: torch.Tensor, dt: float = 0.01, steps: int = 450):
    """Keep balls that clear the net (z >= 1.55 at x=0) and land in receiver's singles court."""
    kd = 0.00110 / 0.00519
    gv = torch.tensor((0.0, 0.0, -9.81), device=pos.device, dtype=pos.dtype)
    p = pos.clone()
    v = vel.clone()
    n = p.shape[0]
    net_z = torch.full((n,), -torch.inf, device=p.device, dtype=p.dtype)
    alive = p[:, 2] > 0.03
    for _ in range(steps):
        sp = torch.linalg.norm(v, dim=-1, keepdim=True)
        vm = v + 0.5 * dt * (gv - kd * sp * v)
        spm = torch.linalg.norm(vm, dim=-1, keepdim=True)
        vn = v + dt * (gv - kd * spm * vm)
        pn = torch.where(alive[:, None], p + dt * vm, p)
        cross = alive & (p[:, 0] > 0.0) & (pn[:, 0] <= 0.0)
        a = p[:, 0] / torch.where(cross, p[:, 0] - pn[:, 0], torch.ones_like(p[:, 0])).clamp(min=1e-9)
        net_z = torch.where(cross, p[:, 2] + a * (pn[:, 2] - p[:, 2]), net_z)
        v = torch.where(alive[:, None], vn, v)
        p = pn
        alive = alive & (p[:, 2] > 0.03)
    xo = -p[:, 0]
    in_court = (net_z >= 1.55) & (xo >= 0.05) & (xo <= 6.70) & (p[:, 1].abs() <= 2.59) & (vel[:, 0] < -0.5)
    return in_court, net_z, p[:, :2]


def main():
    task = "BadmintonLab-Game-Play"
    cfg = parse_env_cfg(task, num_envs=args.num_envs)
    cfg.seed = args.seed
    env = gym.make(task, cfg=cfg)
    obs, _ = env.reset()
    u = env.unwrapped
    dev = u.device
    n = u.num_envs
    pol0 = torch.jit.load(args.model0, map_location=dev).eval()
    pol1 = torch.jit.load(args.model1, map_location=dev).eval()
    sh = u.scene["shuttle"]
    origins = u.scene.env_origins

    all_hits = torch.zeros(n, dtype=torch.long, device=dev)
    pend0 = torch.zeros(n, dtype=torch.bool, device=dev)  # side 0 hit a 2nd+ ball last step
    pend1 = torch.zeros(n, dtype=torch.bool, device=dev)  # side 1 hit a 2nd+ ball last step
    pend_shot_num = torch.zeros(n, dtype=torch.long, device=dev)
    pre_hit = torch.zeros(n, 2, dtype=torch.bool, device=dev)
    orig_reset = u._reset_idx

    def reset_snap(env_ids):
        ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
        pre_hit[ids] = u.just_hit[ids]
        return orig_reset(env_ids)

    u._reset_idx = reset_snap
    pos_l, vel_l, shot_l = [], [], []
    kept_total = 0
    raw_total = 0
    rallies_done = 0
    mirror = torch.tensor((-1.0, -1.0, 1.0), device=dev)
    sim_t, wall = 0.0, time.time()

    while kept_total < args.returns and sim_t < args.max_sim_s:
        with torch.inference_mode():
            a0 = pol0(obs["player_0"]).to(device=dev, dtype=torch.float32)
            a1 = pol1(obs["player_1"]).to(device=dev, dtype=torch.float32)
            pre_hit.zero_()
            obs, info = env.step(torch.cat((a0, a1), dim=-1))
        sim_t += u.step_dt
        resolved = info["rally_resolved"]

        # Record 1 step after side 1's 2nd+ hit (already in side 0 receiver frame)
        r1 = pend1 & ~resolved
        if r1.any():
            ids = r1.nonzero().flatten()
            p = (sh.data.root_pos_w[ids] - origins[ids]).cpu()
            v = sh.data.root_lin_vel_w[ids].cpu()
            sn = pend_shot_num[ids].cpu()
            raw_total += int(ids.numel())
            ok, _, _ = filter_in_court(p, v)
            if ok.any():
                pos_l.append(p[ok])
                vel_l.append(v[ok])
                shot_l.append(sn[ok])
                kept_total += int(ok.sum())

        # Record 1 step after side 0's 2nd+ hit (mirror into receiver frame)
        r0 = pend0 & ~resolved
        if r0.any():
            ids = r0.nonzero().flatten()
            p = ((sh.data.root_pos_w[ids] - origins[ids]) * mirror).cpu()
            v = (sh.data.root_lin_vel_w[ids] * mirror).cpu()
            sn = pend_shot_num[ids].cpu()
            raw_total += int(ids.numel())
            ok, _, _ = filter_in_court(p, v)
            if ok.any():
                pos_l.append(p[ok])
                vel_l.append(v[ok])
                shot_l.append(sn[ok])
                kept_total += int(ok.sum())

        hits_now = torch.where(resolved[:, None], pre_hit, u.just_hit)
        h0 = hits_now[:, 0]
        h1 = hits_now[:, 1]
        is_rally_shot = all_hits >= 1  # all_hits == 0 is the opening serve

        pend0 = h0 & is_rally_shot & ~resolved
        pend1 = h1 & is_rally_shot & ~resolved
        all_hits += h0.long() + h1.long()
        pend_shot_num = torch.where(pend0 | pend1, all_hits, pend_shot_num)

        if resolved.any():
            ids = resolved.nonzero().flatten()
            rallies_done += int(ids.numel())
            all_hits[ids] = 0
            pend0[ids] = False
            pend1[ids] = False
            pend_shot_num[ids] = 0

    pos = torch.cat(pos_l)[: args.returns]
    vel = torch.cat(vel_l)[: args.returns]
    shots = torch.cat(shot_l)[: args.returns]
    shot_hist = {int(k): int((shots == k).sum()) for k in sorted(shots.unique().tolist())}
    stats = {
        "kept": int(pos.shape[0]),
        "raw_candidates": raw_total,
        "rallies_done": rallies_done,
        "shot_num_hist": shot_hist,
    }
    torch.save(
        {
            "pos": pos,
            "vel": vel,
            "shots": shots,
            "frame": "side0 env-local (receiver), net x=0",
            "model0": args.model0,
            "model1": args.model1,
            "physics_dt": u.physics_dt,
            "decimation": cfg.decimation,
            "stats": stats,
        },
        args.out,
    )
    print(f"[RECORD_RALLIES] {stats} sim_s={sim_t:.1f} wall_s={time.time() - wall:.1f} -> {args.out}", flush=True)
    print(f"[RECORD_RALLIES] pos mean {pos.mean(0).tolist()} vel mean {vel.mean(0).tolist()}", flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
