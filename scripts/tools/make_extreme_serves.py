"""Generate synthetic extreme serve files (.pt) in the exact format of serves_*.pt
so they can be evaluated directly via eval_grid.py --serves or eval_serve.py.

Extreme categories:
1.serves_ext_high_lob.pt   : Ultra-high lobs (apex > 5.0 m, landing deep 4.5-6.5 m)
2.serves_ext_net_drop.pt   : Tight net drops (apex < 2.2 m, net_z 1.56-1.85 m, landing 0.4-1.8 m from net)
3.serves_ext_cross_wide.pt : Extreme sideline cross-court shots (|y| in [2.10, 2.55] m)
4.serves_ext_fast_drive.pt : Fast flat drives (speed 18-23 m/s, apex < 2.3 m, landing 4.0-6.5 m)
5.serves_ext_backline.pt   : Deep back-boundary shots (landing x in [5.80, 6.65] m behind net)
"""

import os
import sys
import torch

sys.path.insert(0, "D:/rl-badminton-dev/_recv_s5b/source/badmintonlab_game")
from badmintonlab_game.tasks.manager_based.badmintonlab_game.receive import core


def sample_extreme(seed: int, n_pool: int = 800_000):
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def u(lo, hi):
        return lo + (hi - lo) * torch.rand(n_pool, generator=gen)

    # Launch from opponent half (x in [1.2, 5.5], y in [-2.3, 2.3], z in [0.7, 1.4])
    pos = torch.stack((u(1.2, 5.5), u(-2.3, 2.3), u(0.7, 1.4)), dim=-1)
    sp = u(5.0, 24.0)
    el = torch.deg2rad(u(-4.0, 72.0))
    az = torch.deg2rad(u(-38.0, 38.0))
    vel = torch.stack(
        (-sp * torch.cos(el) * torch.cos(az), sp * torch.cos(el) * torch.sin(az), sp * torch.sin(el)),
        dim=-1,
    )
    net_z, land, t_land, apex = core.simulate_flight(pos, vel)
    xo = -land[:, 0]  # distance behind net on our side
    yo = land[:, 1]
    in_court = (net_z >= 1.56) & (xo >= 0.3) & (xo <= 6.68) & (yo.abs() <= 2.57) & (t_land >= 0.45)

    out_dir = "D:/rl-badminton-dev/recv_logs/serves"
    os.makedirs(out_dir, exist_ok=True)

    categories = {
        "serves_ext_high_lob": in_court & (apex >= 5.0) & (xo >= 4.0) & (xo <= 6.5),
        "serves_ext_net_drop": in_court & (net_z <= 1.90) & (apex <= 2.30) & (xo >= 0.4) & (xo <= 1.85),
        "serves_ext_cross_wide": in_court & (yo.abs() >= 2.15) & (yo.abs() <= 2.56) & (xo >= 2.0),
        "serves_ext_fast_drive": in_court & (sp >= 18.0) & (apex <= 2.35) & (xo >= 4.0) & (xo <= 6.5),
        "serves_ext_backline": in_court & (xo >= 5.80) & (xo <= 6.65),
    }

    for name, mask in categories.items():
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)[:600]
        p_sel = pos[idx].clone()
        v_sel = vel[idx].clone()
        l_sel = land[idx].clone()
        ap_sel = apex[idx].clone()
        nz_sel = net_z[idx].clone()
        path = os.path.join(out_dir, f"{name}.pt")
        torch.save(
            {
                "pos": p_sel,
                "vel": v_sel,
                "land": l_sel,
                "apex": ap_sel,
                "net_z": nz_sel,
                "style": name,
            },
            path,
        )
        print(
            f"[EXTREME] {name:24s}: count={len(p_sel):4d} | "
            f"dist_net={(-l_sel[:,0]).mean():.2f}m | |y|={l_sel[:,1].abs().mean():.2f}m | "
            f"apex={ap_sel.mean():.2f}m | speed={v_sel.norm(dim=-1).mean():.2f}m/s"
        )


if __name__ == "__main__":
    sample_extreme(seed=20261204)
