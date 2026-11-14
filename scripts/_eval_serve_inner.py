"""Inner process for ``eval_serve.py``: runs inside the play package, reads only play's info and state.

play resets a resolved court inside ``env.step`` before it returns, and its ``_reset_idx``
clears ``just_hit``. Reading the robot or ``just_hit`` after ``step`` therefore sees the
next rally on those courts. We wrap ``_reset_idx`` (bookkeeping only, play's rules are
untouched) to snapshot the last state of a rally before it is cleared.
"""

import argparse
import json
import sys
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--play_root", required=True)
parser.add_argument("--model0", required=True)
parser.add_argument("--model1", required=True)
parser.add_argument("--ours", type=int, required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--rallies", type=int, default=200)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--watchdog_s", type=float, default=60.0)
parser.add_argument("--fall_height", type=float, default=0.45)
parser.add_argument("--trace_out", default=None, help="11-13: save a per-step trace (shuttle, both roots, hits) of the first --trace_envs courts")
parser.add_argument("--trace_envs", type=int, default=8)
parser.add_argument("--upright_cos", type=float, default=0.70, help="Fall also if projected-gravity z > -this (trunk tilt > ~45 deg), as in training. Use -1 for height only.")
AppLauncher.add_app_launcher_args(parser)
args, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import badmintonlab_game  # noqa: E402
import badmintonlab_game.tasks  # noqa: E402,F401

assert args.play_root.replace("\\", "/").lower() in badmintonlab_game.__file__.replace("\\", "/").lower(), (
    f"not the play package: {badmintonlab_game.__file__}"
)


def _load(path, device):
    if path == "zero":
        return lambda obs: torch.zeros(obs.shape[0], 23, device=device)
    return torch.jit.load(path, map_location=device).eval()


def main():
    task = "BadmintonLab-Game-Play"
    cfg = parse_env_cfg(task, num_envs=args.num_envs)
    cfg.seed = args.seed
    env = gym.make(task, cfg=cfg)
    obs, _ = env.reset()
    u = env.unwrapped
    device = u.device
    pols = [_load(args.model0, device), _load(args.model1, device)]
    me, other = args.ours, 1 - args.ours
    n = u.num_envs
    keys = ("rallies", "legal", "served_in", "served_in_standing", "height", "double", "no_hit", "net", "out", "fell", "watchdog", "hits_ours",
            "won", "lost")  # 11-14: won/lost = play's rally winner (any reason); watchdog rallies are neither
    stats = {"serve": {k: 0 for k in keys}, "receive": {k: 0 for k in keys}}
    dims = [int(obs["player_0"].shape[-1]), int(obs["player_1"].shape[-1])]
    server = u.next_hitter.clone()
    ours_hit = torch.zeros(n, dtype=torch.bool, device=device)
    ours_hits = torch.zeros(n, dtype=torch.long, device=device)
    # 11-11 rally metrics: hits of both sides per rally, and our distance to the ready position at the moment
    # the opponent hits (= how well we recovered before the next ball).
    all_hits = torch.zeros(n, dtype=torch.long, device=device)
    sign = 1.0 if me == 0 else -1.0
    ready_xy = torch.tensor((sign * -3.251, sign * 0.605), device=device)
    pre_opp_hit = torch.zeros(n, dtype=torch.bool, device=device)
    home_at_opp_hit = []
    rally_hits = {"serve": [], "receive": []}
    fell = torch.zeros(n, dtype=torch.bool, device=device)
    started = torch.zeros(n, device=device)
    sim_t = 0.0
    total = 0
    robot = u.scene[f"robot_{me}"]
    origin_z = u.scene.env_origins[:, 2]
    # Snapshots taken inside play's step, just before a resolved court is reset.
    pre_z = torch.zeros(n, device=device)
    pre_hit = torch.zeros(n, dtype=torch.bool, device=device)
    pre_gz = torch.full((n,), -1.0, device=device)
    original_reset = u._reset_idx

    def reset_with_snapshot(env_ids):
        ids = torch.as_tensor(env_ids, device=device, dtype=torch.long)
        pre_z[ids] = robot.data.root_pos_w[ids, 2] - origin_z[ids]
        pre_hit[ids] = u.just_hit[ids, me]
        pre_opp_hit[ids] = u.just_hit[ids, other]
        pre_gz[ids] = robot.data.projected_gravity_b[ids, 2]
        return original_reset(env_ids)

    u._reset_idx = reset_with_snapshot
    fall_t = torch.full((n,), -1.0, device=device)
    hit_t = torch.full((n,), -1.0, device=device)
    timing = {"serve": {"len": [], "hit": [], "fall": [], "fall_after_hit": []}, "receive": {"len": [], "hit": [], "fall": [], "fall_after_hit": []}}
    keys = keys + ("fell_before_hit", "fell_after_hit")
    for s_ in stats.values():
        s_.update({k: 0 for k in ("fell_before_hit", "fell_after_hit")})
    wall = time.time()
    tk = min(args.trace_envs, n)
    trace = []  # per step: [t, shuttle xyz, robot0 xyz, robot1 xyz, hit0, hit1, resolved] for courts < tk
    rally_id = torch.zeros(n, dtype=torch.long, device=device)
    rob = [u.scene["robot_0"], u.scene["robot_1"]]
    while total < args.rallies * n:
        with torch.inference_mode():
            a0 = pols[0](obs["player_0"]).to(device=device, dtype=torch.float32)
            a1 = pols[1](obs["player_1"]).to(device=device, dtype=torch.float32)
            obs, info = env.step(torch.cat((a0, a1), dim=-1))
        sim_t += u.step_dt
        resolved = info["rally_resolved"]
        if args.trace_out:
            org = u.scene.env_origins[:tk]
            hits_now = torch.where(resolved[:tk, None], torch.stack((pre_hit, pre_opp_hit), -1)[:tk] if me == 0 else torch.stack((pre_opp_hit, pre_hit), -1)[:tk], u.just_hit[:tk])
            row = torch.cat((torch.full((tk, 1), sim_t, device=device), rally_id[:tk, None].float(),
                             u._shuttle.data.root_pos_w[:tk] - org, rob[0].data.root_pos_w[:tk] - org, rob[1].data.root_pos_w[:tk] - org,
                             hits_now.float(), resolved[:tk, None].float(), (sim_t - started[:tk, None]) > args.watchdog_s), dim=-1)
            trace.append(row.cpu())
        # On resolved courts the live state already belongs to the next rally: use the snapshots.
        new_hit = torch.where(resolved, pre_hit, u.just_hit[:, me])
        z = torch.where(resolved, pre_z, robot.data.root_pos_w[:, 2] - origin_z)
        hit_t = torch.where(new_hit & (hit_t < 0), torch.full_like(hit_t, sim_t), hit_t)
        ours_hit |= new_hit
        ours_hits += new_hit.long()
        opp_hit = torch.where(resolved, pre_opp_hit, u.just_hit[:, other])
        all_hits += new_hit.long() + opp_hit.long()
        if opp_hit.any():
            xy = robot.data.root_pos_w[:, :2] - u.scene.env_origins[:, :2]
            dh = torch.linalg.norm(xy - ready_xy, dim=-1)
            # skip the opponent's opening serve: only returns after one of our hits count
            m = opp_hit & ~resolved & (ours_hits > 0)
            home_at_opp_hit.extend(dh[m].tolist())
        gz = torch.where(resolved, pre_gz, robot.data.projected_gravity_b[:, 2])
        now_fell = (z < args.fall_height) | (gz > -args.upright_cos)
        fall_t = torch.where(now_fell & (fall_t < 0), torch.full_like(fall_t, sim_t), fall_t)
        fell |= now_fell
        stuck = (sim_t - started) > args.watchdog_s
        done = resolved | stuck
        if done.any():
            for i in done.nonzero().flatten().tolist():
                role = "serve" if int(server[i]) == me else "receive"
                s = stats[role]
                s["rallies"] += 1
                total += 1
                if stuck[i] and not info["rally_resolved"][i]:
                    s["watchdog"] += 1
                    continue
                won = int(info["rally_winner"][i]) == me
                s["won"] += int(won)
                s["lost"] += int(not won)
                height = bool(info["serve_height_fault"][i]) and role == "serve" and not won
                double = bool(info["double_hit_fault"][i]) and not won
                s["height"] += int(height)
                s["double"] += int(double)
                # A high serve never registers as a hit, so it is a fault, not a miss.
                s["legal"] += int(bool(ours_hit[i]) and not double)
                s["no_hit"] += int(not ours_hit[i] and not height)
                s["served_in"] += int(won and bool(ours_hit[i]))
                # Same definition as the training metric Serve/in: a won serve only counts if the server is still up.
                s["served_in_standing"] += int(won and bool(ours_hit[i]) and not bool(fell[i]))
                s["fell"] += int(fell[i])
                s["hits_ours"] += int(ours_hits[i])
                rally_hits[role].append(int(all_hits[i]))
                t0 = float(started[i])
                tl = timing[role]
                tl["len"].append(sim_t - t0)
                if hit_t[i] >= 0:
                    tl["hit"].append(float(hit_t[i]) - t0)
                if fall_t[i] >= 0:
                    tl["fall"].append(float(fall_t[i]) - t0)
                    after = hit_t[i] >= 0 and fall_t[i] >= hit_t[i]
                    s["fell_after_hit"] += int(after)
                    s["fell_before_hit"] += int(not after)
                    if after:
                        tl["fall_after_hit"].append(float(fall_t[i] - hit_t[i]))
            # Rally state of the resolved courts was reset by play; capture the new server.
            server[done] = u.next_hitter[done]
            ours_hit[done] = False
            ours_hits[done] = 0
            all_hits[done] = 0
            fell[done] = False
            fall_t[done] = -1.0
            hit_t[done] = -1.0
            started[done] = sim_t
            rally_id[done] += 1
    def summary(xs):
        if not xs:
            return None
        xs = sorted(xs)
        q = lambda f: round(xs[min(len(xs) - 1, int(f * len(xs)))], 3)  # noqa: E731
        return {"n": len(xs), "p10": q(0.1), "p50": q(0.5), "p90": q(0.9)}

    for role, s in stats.items():
        r = max(s["rallies"], 1)
        s["rates"] = {k: s[k] / r for k in keys if k != "rallies"}
        # Seconds from the rally start (hit, fall, rally length) and from our hit to the fall.
        s["timing_s"] = {k: summary(v) for k, v in timing[role].items()}
    for role, s in stats.items():
        h = rally_hits[role]
        s["rally_hits"] = {"mean": sum(h) / max(len(h), 1), "hist": {str(k): h.count(k) for k in sorted(set(h))}}
    out_home = summary(home_at_opp_hit)
    if home_at_opp_hit:
        out_home["within_0.5"] = sum(x < 0.5 for x in home_at_opp_hit) / len(home_at_opp_hit)
        out_home["within_1.0"] = sum(x < 1.0 for x in home_at_opp_hit) / len(home_at_opp_hit)
    out = dict(home_d_at_opp_hit=out_home, obs_dims=dims, num_envs=n, seed=args.seed, wall_s=time.time() - wall, **stats)
    if args.trace_out:
        torch.save({"cols": ["t", "rally", "sx", "sy", "sz", "r0x", "r0y", "r0z", "r1x", "r1y", "r1z", "hit0", "hit1", "resolved", "stuck"],
                    "data": torch.stack(trace, 1), "ours": me, "step_dt": float(u.step_dt)}, args.trace_out)
    print("[SERVE_EVAL]" + json.dumps(out), flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        # Kit can hang in close() after an exception; print and exit hard instead.
        import os
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        app.close()
