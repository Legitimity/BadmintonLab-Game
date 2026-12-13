"""Generate all 9 publication-quality figures for the final experimental report (Appendix C).
Outputs both high-res PNG (300 dpi) and vector PDF into D:/Legitimity/badminton/figures/
and copies them into archive_2026-11-13/figures/.
"""

import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

# Configure Chinese font and clean academic styling
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.28
plt.rcParams["grid.linestyle"] = "--"

FIG_DIR = Path("D:/Legitimity/badminton/figures")
ARCH_FIG_DIR = Path("D:/Legitimity/badminton/archive_2026-11-13/figures")
LOGS = Path("D:/rl-badminton-dev/recv_logs")

FIG_DIR.mkdir(parents=True, exist_ok=True)
ARCH_FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig, name: str):
    png_p = FIG_DIR / f"{name}.png"
    pdf_p = FIG_DIR / f"{name}.pdf"
    fig.savefig(png_p, bbox_inches="tight", dpi=300)
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(ARCH_FIG_DIR / f"{name}.png", bbox_inches="tight", dpi=300)
    fig.savefig(ARCH_FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {name}.png & .pdf")


# ==============================================================================
# Fig 1: S1 V4 Speed Curriculum Progression (Level & v_to_station over iters)
# ==============================================================================
def make_fig1_s1v4():
    log_path = LOGS / "s1v4.log"
    lvls, vs, st_oks, d_p50s = [], [], [], []
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("[Recv]"):
                m_lvl = re.search(r"lvl=(\d+)", line)
                m_v = re.search(r"v_to_station=([0-9.]+)", line)
                m_st = re.search(r"station_ok=([0-9.]+)", line)
                m_d = re.search(r"d_p50=([0-9.]+)", line)
                if m_lvl and m_v and m_st and m_d:
                    lvls.append(int(m_lvl.group(1)))
                    vs.append(float(m_v.group(1)))
                    st_oks.append(float(m_st.group(1)) * 100.0)
                    d_p50s.append(float(m_d.group(1)))

    iters = np.arange(1, len(lvls) + 1)
    # Smooth with window 25
    def smooth(arr, w=25):
        a = np.array(arr, dtype=float)
        if len(a) < w:
            return a
        return np.convolve(a, np.ones(w) / w, mode="valid")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)

    ax1.plot(iters, lvls, color="#1f77b4", lw=2.2, label="当前速度课程档位 (Level 0→6)")
    ax1.set_xlabel("S1 V4 训练轮数 (Iteration, 起点 it=3000)")
    ax1.set_ylabel("课程档位 Level (按所需移速分级)", color="#1f77b4")
    ax1.set_yticks(range(0, 8))
    ax1.set_ylim(-0.3, 6.8)

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    w = 30
    v_sm = smooth(vs, w)
    ax1_r.plot(iters[w - 1:], v_sm, color="#d62728", lw=2.0, label="朝目标站位平均移速 (m/s, 30轮滑动均值)")
    ax1_r.axhline(0.65, color="gray", ls=":", lw=1.2, label="旧版距离课程 S1 移速上限 (~0.65 m/s)")
    ax1_r.set_ylabel("朝站位目标移动速度 v_to_station (m/s)", color="#d62728")
    ax1_r.set_ylim(0.3, 1.45)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8.5)
    ax1.set_title("(a) S1 V4 速度课程档位晋升与移速突破")

    st_sm = smooth(st_oks, w)
    d_sm = smooth(d_p50s, w)
    ax2.plot(iters[w - 1:], st_sm, color="#2ca02c", lw=2.0, label="到位率 station_ok (%)")
    ax2.set_xlabel("S1 V4 训练轮数 (Iteration)")
    ax2.set_ylabel("到位率 station_ok (%)", color="#2ca02c")
    ax2.set_ylim(20, 100)

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(iters[w - 1:], d_sm, color="#9467bd", lw=2.0, label="击球时刻距目标位中位距离 d_p50 (m)")
    ax2_r.set_ylabel("距目标位中位距离 d_p50 (m)", color="#9467bd")
    ax2_r.set_ylim(0.05, 0.65)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.5)
    ax2.set_title("(b) 随课程难度提升的到位率与距离收敛")

    save_fig(fig, "fig1_s1v4_curriculum")


# ==============================================================================
# Fig 2 & Fig 3: S2 Over-training Degradation vs S3 Return Quality Recovery
# ==============================================================================
def make_fig2_fig3_s2_s3():
    def get_rate(fn):
        p = LOGS / fn
        if not p.exists():
            return np.nan, np.nan
        d = json.loads(p.read_text(encoding="utf-8"))
        rc = d.get("receive", {})
        rates = rc.get("rates_on_served_in", rc.get("rates", {}))
        win = rates.get("won", rc.get("won", 0) / max(1, rc.get("served_in", rc.get("rallies", 1)))) * 100.0
        touch = rates.get("touched", rates.get("hits_ours", 0)) * 100.0
        return win, touch

    # Fig 2: S2 degradation over checkpoints (+1000, +1500, +2000, +2759 iters)
    ckpts_s2 = ["+1000 (it 8749)", "+1500 (it 9249)\n[选定 S3 起点]", "+2000 (it 9749)", "+2759 (it 10509)"]
    files_s0 = [
        "eval_play_s2v4b_s2_1000_8749_s0.json",
        "eval_play_s2v4b_s2_1500_9249_s0.json",
        "eval_play_s2v4b_s2_2000_9749_s0.json",
        "eval_play_s2v4b_10509_s0.json",
    ]
    files_s4 = [
        "eval_play_s2v4b_s2_1000_8749_s4.json",
        "eval_play_s2v4b_s2_1500_9249_s4.json",
        "eval_play_s2v4b_s2_2000_9749_s4.json",
        "eval_play_s2v4b_10509_s4.json",
    ]

    s0_win = [get_rate(f)[0] for f in files_s0]
    s0_touch = [min(100.0, get_rate(f)[1]) for f in files_s0]
    s4_win = [get_rate(f)[0] for f in files_s4]
    s4_touch = [min(100.0, get_rate(f)[1]) for f in files_s4]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), constrained_layout=True)
    x = np.arange(len(ckpts_s2))
    ax1.plot(x, s0_touch, "o--", color="#aec7e8", lw=1.8, label="接 s0 触球率 (%)")
    ax1.plot(x, s0_win, "s-", color="#1f77b4", lw=2.4, label="接 s0 回球进界得分率 (%)")
    ax1.plot(x, s4_touch, "^--", color="#ffbb78", lw=1.8, label="接 s4 触球率 (%)")
    ax1.plot(x, s4_win, "D-", color="#ff7f0e", lw=2.4, label="接 s4 回球进界得分率 (%)")
    for i in range(len(x)):
        ax1.annotate(f"{s0_win[i]:.1f}%", (x[i], s0_win[i] + 3), ha="center", fontsize=8.5, color="#1f77b4", fontweight="bold")
        ax1.annotate(f"{s4_win[i]:.1f}%", (x[i], max(2, s4_win[i] - 7)), ha="center", fontsize=8.5, color="#d62728", fontweight="bold")
    ax1.set_xticks(x, ckpts_s2, fontsize=8.5)
    ax1.set_ylim(-2, 108)
    ax1.set_ylabel("比率 (%)")
    ax1.set_title("(a) S2 阶段：仅奖励挥拍击中导致后期回球进界率崩塌")
    ax1.legend(loc="center left", fontsize=8)

    # Panel (b): S2_1500 vs S3_1500 vs S4_2000 vs S5e_500 across 4 classic serves
    styles = ["s0 (常规)", "s4 (网前小球)", "s2 (正手宽球)", "s3 (反手宽球)"]
    s2_1500_rates = [
        get_rate("eval_play_s2v4b_s2_1500_9249_s0.json")[0],
        get_rate("eval_play_s2v4b_s2_1500_9249_s4.json")[0],
        get_rate("eval_play_s2v4b_s2_1500_9249_s2.json")[0],
        get_rate("eval_play_s2v4b_s2_1500_9249_s3.json")[0],
    ]
    s3_1500_rates = [
        get_rate("eval_play_s3_s3_1500_10748_s0.json")[0],
        get_rate("eval_play_s3_s3_1500_10748_s4.json")[0],
        get_rate("eval_play_s3_s3_1500_10748_s2.json")[0],
        get_rate("eval_play_s3_s3_1500_10748_s3.json")[0],
    ]
    s5e_500_rates = [
        get_rate("s5e_500_full_eval/recv_500_vs_s0.json")[0],
        get_rate("s5e_500_full_eval/recv_500_vs_s4.json")[0],
        get_rate("s5e_early_eval/recv_500_vs_s2.json")[0],
        get_rate("s5e_500_full_eval/recv_500_vs_s3.json")[0],
    ]

    xb = np.arange(len(styles))
    w = 0.26
    b1 = ax2.bar(xb - w, s2_1500_rates, width=w, color="#ff9896", edgecolor="black", lw=0.6, label="S2 (s2_1500, 无回球质量奖励)")
    b2 = ax2.bar(xb, s3_1500_rates, width=w, color="#98df8a", edgecolor="black", lw=0.6, label="S3 (s3_1500, 加入 ret_pred + ret_result)")
    b3 = ax2.bar(xb + w, s5e_500_rates, width=w, color="#1f77b4", edgecolor="black", lw=0.6, label="S5e_500 (最终主力)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(xb, styles, fontsize=9)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Play (1 ms) 接发得分率 (%)")
    ax2.set_title("(b) S3 引入回球质量奖励后四种发球进界率跃升")
    ax2.legend(loc="lower right", fontsize=8)

    save_fig(fig, "fig2_s2_degradation_and_s3_recovery")


# ==============================================================================
# Fig 4: P7 Flat-Long Serve Curriculum & Landing Distribution (s0/s2/s3/s4/L1/L2/L3)
# ==============================================================================
def make_fig4_p7_serves():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)

    # Panel (a): P7 target curriculum progression (x distance & launch speed)
    def parse_evals(p):
        xs, ys, vs, labels = [], [], [], []
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 9:
                labels.append(parts[0].replace("model_", "").replace("target_step_", "step"))
                xs.append(float(parts[3]))
                ys.append(float(parts[4]))
                vs.append(float(parts[6]))
        return labels, xs, ys, vs

    _, x_l1, _, v_l1 = parse_evals(LOGS / "p7/l1/EVALS.txt")
    _, x_l2, y_l2, v_l2 = parse_evals(LOGS / "p7/l2/EVALS.txt")
    _, x_l3, y_l3, v_l3 = parse_evals(LOGS / "p7/l3/EVALS.txt")

    ax1.plot(range(len(x_l1)), x_l1, "o-", color="#2ca02c", lw=2.0, label="P7-L1 (中路平远) 落点离网 x (m)")
    ax1.plot(range(1, len(x_l2) + 1), x_l2, "s-", color="#1f77b4", lw=2.0, label="P7-L2 (正手边线平远) 落点离网 x (m)")
    ax1.plot(range(1, len(x_l3) + 1), x_l3, "^-", color="#d62728", lw=2.0, label="P7-L3 (反手边线平远) 落点离网 x (m)")
    ax1.axhline(1.56, color="gray", ls=":", label="起点 p3_final (s0) 落点 (1.56 m, 9.1 m/s)")
    ax1.set_xlabel("课程推进检查点序号 (3000 → 4800 轮)")
    ax1.set_ylabel("发球落点离网距离 x (m)")
    ax1.set_ylim(1.0, 5.5)
    ax1.legend(loc="lower right", fontsize=8)
    ax1.set_title("(a) P7 平远发球目标推进课程：落点从 1.6 m 推至 4.8–5.0 m")

    # Panel (b): Court top-view of recorded serve landings (s0, s2, s3, s4, L1, L2, L3)
    # Draw half court (x from 0 to 6.70 m, y from -2.59 to +2.59 m)
    rect = patches.Rectangle((0, -2.59), 6.70, 5.18, linewidth=1.8, edgecolor="black", facecolor="#f4f9f4", zorder=0)
    ax2.add_patch(rect)
    # Service lines: short service line at 1.98 m, center line, back boundary 6.70 m
    ax2.axvline(1.98, color="black", lw=1.0, ls="--", alpha=0.6)
    ax2.plot([1.98, 6.70], [0, 0], color="black", lw=1.0, ls="--", alpha=0.6)
    ax2.axvline(0.0, color="#333333", lw=2.5, label="球网 (x = 0)")

    serve_specs = [
        ("serves_s0.pt", "s0 (常规 p3_final)", "#7f7f7f", "o"),
        ("serves_s4.pt", "s4 (网前小球)", "#9467bd", "v"),
        ("serves_s2.pt", "s2 (正手宽球)", "#17becf", "<"),
        ("serves_s3.pt", "s3 (反手宽球)", "#bcbd22", ">"),
        ("serves_l1.pt", "P7-L1 (中路平远, 19.1m/s)", "#2ca02c", "P"),
        ("serves_l2.pt", "P7-L2 (正手平远, 18.9m/s)", "#1f77b4", "s"),
        ("serves_l3.pt", "P7-L3 (反手平远, 19.1m/s)", "#d62728", "*"),
    ]
    for fn, label, col, mk in serve_specs:
        p = LOGS / "serves" / fn
        if not p.exists():
            continue
        d = torch.load(p, map_location="cpu", weights_only=False)
        pos, vel = d["pos"][:150].float(), d["vel"][:150].float()
        # Simulate landing
        from badmintonlab_game.tasks.manager_based.badmintonlab_game.receive import core
        _, land, _, _ = core.simulate_flight(pos, vel)
        xo = (-land[:, 0]).numpy()
        yo = land[:, 1].numpy()
        ax2.scatter(xo, yo, s=22 if mk != "*" else 45, c=col, marker=mk, alpha=0.75, label=label, zorder=3)

    ax2.set_xlim(-0.2, 6.95)
    ax2.set_ylim(-2.85, 2.85)
    ax2.set_xlabel("接球方半场离网距离 |x| (m) [底线 = 6.70 m]")
    ax2.set_ylabel("横向坐标 y (m) [+反手侧 / -正手侧, 边线 = ±2.59 m]")
    ax2.set_title("(b) 七种真实发球风格在接球方半场的落点分布俯视图")
    ax2.legend(loc="upper left", fontsize=7.5, framealpha=0.9)

    save_fig(fig, "fig3_p7_serves_curriculum_and_landings")


# ==============================================================================
# Fig 5: S5c vs S5d Return Landing Scatter & Probe Diagnosis (The 51 -> 3 wide fix)
# ==============================================================================
def make_fig5_s5c_vs_s5d_returns():
    p_s5c = LOGS / "outeval/ret_c_vs_base.json"
    p_s5d = LOGS / "s5deval/match_vs_base.json"
    p_v2 = LOGS / "outeval/ret_v2_vs_base.json"

    dc = json.loads(p_s5c.read_text(encoding="utf-8"))["ret_pairs"]
    dd = json.loads(p_s5d.read_text(encoding="utf-8"))["ret_pairs"]
    dv = json.loads(p_v2.read_text(encoding="utf-8"))["ret_pairs"]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4), constrained_layout=True)

    datasets = [
        (dv, "(a) S5b-v2 (19345) 接发回球落点\n触球失分 15 球 (出边线仅 3 球, 胜率 98.1%)"),
        (dc, "(b) S5c (21723, 旧平滑边界) 接发回球落点\n触球失分 67 球 (出边线暴增至 51 球, 胜率 93.1%)"),
        (dd, "(c) S5d (23727, strict_return) 接发回球落点\n触球失分 10 球 (出边线骤降至 3 球, 胜率 98.5%)"),
    ]

    for ax, (pairs, title) in zip(axes, datasets):
        # Filter receive role
        recs = [r for r in pairs if r.get("role") == "receive" and "ret" in r and r["ret"] is not None]
        won_xy = np.array([r["ret"] for r in recs if r.get("won")])
        lost_xy = np.array([r["ret"] for r in recs if not r.get("won")])

        # Court rectangle (x in [0, 6.70], y in [-2.59, 2.59])
        court = patches.Rectangle((0, -2.59), 6.70, 5.18, lw=1.6, edgecolor="black", facecolor="#f7fbf7", zorder=0)
        ax.add_patch(court)
        # Strict margin box (x <= 6.30, |y| <= 2.24)
        strict_box = patches.Rectangle((0, -2.24), 6.30, 4.48, lw=1.2, ls="--", edgecolor="#2ca02c", facecolor="none", zorder=1, label="S5d 满分安全区 (内缩0.35m)")
        ax.add_patch(strict_box)

        if len(won_xy) > 0:
            ax.scatter(won_xy[:, 0], won_xy[:, 1], s=14, c="#1f77b4", alpha=0.55, label=f"得分回球 (n={len(won_xy)})", zorder=2)
        if len(lost_xy) > 0:
            ax.scatter(lost_xy[:, 0], lost_xy[:, 1], s=28, c="#d62728", marker="x", lw=1.5, alpha=0.9, label=f"失分回球 (n={len(lost_xy)})", zorder=3)

        ax.axhline(2.59, color="black", lw=1.2)
        ax.axhline(-2.59, color="black", lw=1.2)
        ax.set_xlim(-0.5, 7.3)
        ax.set_ylim(-3.8, 3.8)
        ax.set_xlabel("回球落点离网距离 x (m)")
        if ax is axes[0]:
            ax.set_ylabel("回球横向落点 y (m) [单打边线 = ±2.59 m]")
        ax.set_title(title, fontsize=9.5)
        ax.legend(loc="upper left", fontsize=7.8, framealpha=0.9)

    save_fig(fig, "fig4_s5c_vs_s5d_return_probe_scatter")


# ==============================================================================
# Fig 6: S5e Self-Play "Inverted-U" Evolution Curve & Forehand-Backhand Seesaw
# ==============================================================================
def make_fig6_s5e_evolution():
    # Data across S5e iterations: 0 (S5d 23727), +500 (24226), +774 (24500), +1000 (24726), +1250 (25000), +1500 (25226), +3040 (26766)
    iters = [0, 500, 774, 1000, 1250, 1500, 3040]
    labels = ["0\n(S5d起点)", "+500\n(s5e_500★)", "+774\n(s5e_750)", "+1000\n(s5e_1000)", "+1250\n(25000)", "+1500\n(s5e_1500)", "+3040\n(末期26766)"]

    vs_l3s5d = [48.1, 64.8, 60.5, 72.9, 64.7, 59.3, 48.1]
    rcv_l3s5d = [20.3, 46.7, 40.3, 61.0, 44.9, 36.2, 42.8]
    srv_l3s5d = [77.8, 82.4, 80.6, 84.2, 82.6, 80.9, 53.5]
    vs_l2s5d = [58.1, 74.6, 54.1, 68.8, 46.7, 58.1, 32.6]

    pure_l3 = [95.3, 99.4, 99.4, 100.0, 96.4, 95.4, 100.0]
    pure_l2 = [93.1, 98.7, 79.2, 89.8, 98.4, 99.1, 76.7]
    pure_s2 = [98.4, 99.1, 96.2, 91.9, 98.4, 99.4, 87.3]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)
    x = np.arange(len(iters))

    ax1.plot(x, vs_l3s5d, "o-", color="#d62728", lw=2.5, ms=7, label="对阵 combo_l3_s5d 总胜率 (%)")
    ax1.plot(x, rcv_l3s5d, "s--", color="#ff7f0e", lw=2.0, ms=6, label="  -> 接 L3 发球局多拍逆转胜率 (%)")
    ax1.plot(x, srv_l3s5d, "^:", color="#2ca02c", lw=1.8, ms=6, label="  -> 我方 L3 发球局胜率 (%)")
    ax1.plot(x, vs_l2s5d, "D-", color="#1f77b4", lw=2.2, ms=6, label="对阵 combo_l2_s5d 总胜率 (%)")

    ax1.axvspan(0.7, 2.2, color="#fff2cc", alpha=0.6, label="自对弈黄金窗口 (+500 ~ +1000 轮)")
    for i, v in enumerate(vs_l3s5d):
        ax1.annotate(f"{v:.1f}%", (x[i], v + 2.2), ha="center", fontsize=8.5, color="#d62728", fontweight="bold")
    for i, v in enumerate(vs_l2s5d):
        ax1.annotate(f"{v:.1f}%", (x[i], v - 5.2), ha="center", fontsize=8.5, color="#1f77b4")

    ax1.set_xticks(x, labels, fontsize=8.5)
    ax1.set_ylim(12, 95)
    ax1.set_ylabel("Play (1 ms, 1024 回合) 胜率 (%)")
    ax1.set_title("(a) S5e 离线多拍自对弈：对打胜率的“倒 U 型”演化曲线")
    ax1.legend(loc="lower left", fontsize=7.8, framealpha=0.92)

    ax2.plot(x, pure_l3, "o-", color="#d62728", lw=2.4, ms=6, label="纯接发：L3 (反手平远, 权重=4)")
    ax2.plot(x, pure_l2, "s-", color="#1f77b4", lw=2.4, ms=6, label="纯接发：L2 (正手平远, 权重=2)")
    ax2.plot(x, pure_s2, "^--", color="#2ca02c", lw=2.0, ms=6, label="纯接发：s2 (正手宽球, 权重=1)")
    ax2.axvline(1, color="#d62728", ls="--", lw=1.4, alpha=0.7, label="选定主力点 s5e_500 (全风格 ≥97.7%)")
    for i in range(len(x)):
        ax2.annotate(f"{pure_l2[i]:.1f}%", (x[i], pure_l2[i] - 2.3), ha="center", fontsize=8, color="#1f77b4", fontweight="bold")

    ax2.set_xticks(x, labels, fontsize=8.5)
    ax2.set_ylim(70, 103)
    ax2.set_ylabel("纯接发单拍得分率 (%)")
    ax2.set_title("(b) 正反手跷跷板效应：超长微调 (+3040 轮) 引发正手 L2/s2 退化")
    ax2.legend(loc="lower left", fontsize=8, framealpha=0.92)

    save_fig(fig, "fig5_s5e_selfplay_inverted_u_curve")


# ==============================================================================
# Fig 7: Full Generational Gauntlet & All-Style Receive Summary (combo_l3_s5e_500)
# ==============================================================================
def make_fig7_s5e500_gauntlet():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6), constrained_layout=True)

    # Panel (a): 7 serve styles comparison across S4_2000, S5b-v2, S5d, S5e_500
    styles = ["s0\n常规", "s4\n网前小球", "s2\n正手宽球", "s3\n反手宽球", "L1\n中路平快", "L2\n正手平远", "L3\n反手平远"]
    v2_rates = [97.4, 98.7, 99.1, 100.0, 99.3, 100.0, 81.6]
    s5d_rates = [99.0, 97.8, 98.4, 100.0, 99.7, 93.1, 95.3]
    s5e500_rates = [97.7, 99.0, 99.1, 99.7, 100.0, 98.7, 99.4]

    x = np.arange(len(styles))
    w = 0.26
    ax1.bar(x - w, v2_rates, width=w, color="#aec7e8", edgecolor="black", lw=0.5, label="S5b-v2 (19345, 练习赛版)")
    ax1.bar(x, s5d_rates, width=w, color="#ffbb78", edgecolor="black", lw=0.5, label="S5d (23727, strict_return)")
    b3 = ax1.bar(x + w, s5e500_rates, width=w, color="#2ca02c", edgecolor="black", lw=0.6, label="S5e_500 (24226, 最终主力)")
    for bar in b3:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1b611b")

    ax1.set_xticks(x, styles, fontsize=8.5)
    ax1.set_ylim(75, 104)
    ax1.axhline(97.7, color="#2ca02c", ls=":", lw=1.2)
    ax1.set_ylabel("纯接发得分率 (%)")
    ax1.set_title("(a) 七种发球风格纯接发对比：S5e_500 全部 ≥97.7% 零死角")
    ax1.legend(loc="lower left", fontsize=8)

    # Panel (b): Generational Gauntlet win rates of combo_l3_s5e_500 vs 10 opponents
    opps = [
        "baseline\n(课程基线)",
        "p3+S3\n(10748)",
        "L2+S4\n(12747)",
        "L2+v2\n(练习赛版)",
        "L2+S5a\n(14937)",
        "L2+S5d\n(23727)",
        "L2+S5b\n(17114)",
        "L3+S5e\n(+3040末期)",
        "L2+S5c\n(21723)",
        "L3+S5d\n(4098r均值)",
        "L3+v2\n(19345)",
    ]
    tot_wins = [97.4, 90.6, 82.7, 81.7, 80.6, 74.6, 71.1, 70.3, 69.7, 65.8, 64.4]
    srv_wins = [98.6, 96.0, 78.0, 85.3, 80.1, 83.0, 65.6, 74.9, 75.9, 83.2, 84.4]
    rcv_wins = [95.9, 84.5, 87.2, 77.9, 81.0, 65.8, 75.9, 66.0, 64.0, 45.5, 43.0]

    xo = np.arange(len(opps))
    bars = ax2.bar(xo, tot_wins, width=0.58, color="#1f77b4", edgecolor="black", lw=0.6, alpha=0.88, label="整场总胜率 (%)")
    ax2.plot(xo, srv_wins, "o--", color="#2ca02c", lw=1.6, ms=5, label="我方发球局胜率 (%)")
    ax2.plot(xo, rcv_wins, "s--", color="#ff7f0e", lw=1.6, ms=5, label="我方接发局胜率 (%)")
    ax2.axhline(50.0, color="red", ls="--", lw=1.2, label="50% 胜负分界线")

    for bar, v in zip(bars, tot_wins):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax2.set_xticks(xo, opps, fontsize=7.5, rotation=20)
    ax2.set_ylim(30, 108)
    ax2.set_ylabel("对局胜率 (%)")
    ax2.set_title("(b) combo_l3_s5e_500 对阵全历史 11 个代际/变体模型车轮战（全胜）")
    ax2.legend(loc="lower left", fontsize=7.8, ncol=2)

    save_fig(fig, "fig6_s5e500_all_styles_and_generational_gauntlet")


# ==============================================================================
# Fig 8: Rally Length & Recovery Distance Evolution (S3 -> S4 -> S5b-v2 -> S5d -> S5e_500)
# ==============================================================================
def make_fig8_rally_and_recovery():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), constrained_layout=True)

    # Panel (a): Self-play / Head-to-head mean rally hits & serve-side advantage
    models = ["S3 自对打\n(无 recover)", "S4 自对打\n(喂球循环)", "L2+S5b-v2\n自对打", "L3+S5d\n自对打", "L3+S5e_500\n自对打 (最终)"]
    mean_hits = [6.6, 12.1, 5.12, 5.78, 12.28]
    srv_win = [52.0, 49.5, 59.5, 78.8, 63.5]

    x = np.arange(len(models))
    b = ax1.bar(x - 0.16, mean_hits, width=0.32, color="#1f77b4", edgecolor="black", lw=0.6, label="自对打平均回合拍数 (Hits/Rally)")
    for bar, v in zip(b, mean_hits):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.2f}拍", ha="center", fontsize=8, color="#1f77b4", fontweight="bold")
    ax1.set_ylabel("平均回合拍数 (Hits)", color="#1f77b4")
    ax1.set_ylim(0, 15.0)

    ax1_r = ax1.twinx()
    ax1_r.grid(False)
    ax1_r.plot(x + 0.16, srv_win, "D-", color="#d62728", lw=2.2, ms=6, label="自对打发球方胜率 (%)")
    for xi, v in zip(x + 0.16, srv_win):
        ax1_r.annotate(f"{v:.1f}%", (xi, v + 2.5), ha="center", fontsize=8, color="#d62728", fontweight="bold")
    ax1_r.set_ylabel("发球方胜率 (%)", color="#d62728")
    ax1_r.set_ylim(35, 92)
    ax1.set_xticks(x, models, fontsize=8.5)
    ax1.set_title("(a) 各阶段自对打回合拍数与攻守平衡演化")

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)

    # Panel (b): Side symmetry & seed invariance of combo_l3_s5e_500
    pairs = ["vs baseline\n(1024r/场)", "vs L2+v2\n(1024r/场)", "vs L3+v2\n(1024r/场)", "vs L2+S5d\n(1024r/场)", "vs L3+S5d\n(Seed 42)", "vs L3+S5d\n(Seed 100)"]
    s0_w = [97.7, 81.2, 63.5, 74.6, 64.8, 68.2]
    s1_w = [97.0, 82.1, 65.3, 74.5, 63.3, 66.8]

    xp = np.arange(len(pairs))
    w = 0.34
    b_s0 = ax2.bar(xp - w / 2, s0_w, width=w, color="#1f77b4", edgecolor="black", lw=0.6, label="Player 0 侧 (Side 0)")
    b_s1 = ax2.bar(xp + w / 2, s1_w, width=w, color="#ff7f0e", edgecolor="black", lw=0.6, label="Player 1 侧 (Side 1, 自动镜像)")
    for b0, b1 in zip(b_s0, b_s1):
        ax2.text(b0.get_x() + b0.get_width() / 2, b0.get_height() + 1.0, f"{b0.get_height():.1f}", ha="center", fontsize=7.2)
        ax2.text(b1.get_x() + b1.get_width() / 2, b1.get_height() + 1.0, f"{b1.get_height():.1f}", ha="center", fontsize=7.2)
    ax2.set_xticks(xp, pairs, fontsize=8)
    ax2.set_ylim(45, 106)
    ax2.set_ylabel("胜率 (%)")
    ax2.set_title("(b) combo_l3_s5e_500 双侧换边与跨随机种子一致性检验")
    ax2.legend(loc="lower left", fontsize=8.5)

    save_fig(fig, "fig7_rally_dynamics_and_symmetry_verification")


# ==============================================================================
# Fig 8: Grid Coverage & Return-In Heatmap Comparison (S3 -> S4 -> S5b-v2 -> S5d -> S5e_500)
# ==============================================================================
def make_fig8_grid_comparison():
    grid_candidates = [
        ("S3 (10748)", LOGS / "grid_s3_1500_10748.json"),
        ("S4 (12747)", LOGS / "grid_s4_2000_12747.json"),
        ("S5b-v2 (19345)", LOGS / "s5b2eval/grid_s5b2_19345.json"),
        ("S5d (23727)", LOGS / "s5e_plan14_eval/grid_s5d_23727.json"),
        ("S5e_500 (24226)", LOGS / "s5e_plan14_eval/grid_s5e_500.json"),
    ]
    available = [(lbl, p) for lbl, p in grid_candidates if p.exists()]
    if len(available) < 2:
        print("[SKIP] fig8_grid_comparison waiting for grid jsons")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    x_bands = ["0.3–1.8m\n(网前)", "1.8–3.2m\n(前中场)", "3.2–4.5m\n(中场)", "4.5–5.6m\n(中后场)", "5.6–6.7m\n(底线区)"]
    colors = ["#9467bd", "#ff7f0e", "#1f77b4", "#d62728", "#2ca02c"]
    xb = np.arange(5)
    w = 0.8 / len(available)

    tot_labels, tot_touch, tot_won, tot_fell = [], [], [], []
    for idx, (lbl, p) in enumerate(available):
        d = json.loads(p.read_text(encoding="utf-8"))
        cell = np.array(d["cell"])
        pr = {k: np.array(v) for k, v in d["per_row"].items()}
        done = pr["done"] > 0
        # 5 x-bands: cell // 15 == ix
        band_won = []
        for ix in range(5):
            sel = ((cell // 15) == ix) & done
            band_won.append(float((pr["won"][sel] / pr["done"][sel]).mean() * 100.0) if sel.sum() > 0 else 0.0)
        offset = (idx - (len(available) - 1) / 2.0) * w
        ax1.bar(xb + offset, band_won, width=w, color=colors[idx % len(colors)], edgecolor="black", lw=0.5, label=lbl)

        tot_labels.append(lbl)
        tot_touch.append(float((pr["touched"][done] / pr["done"][done]).mean() * 100.0))
        tot_won.append(float((pr["won"][done] / pr["done"][done]).mean() * 100.0))
        tot_fell.append(float((pr["fell"][done] / pr["done"][done]).mean() * 100.0))

    ax1.set_xticks(xb, x_bands, fontsize=8.5)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("合成网格球单拍回球进界率 (%)")
    ax1.set_title("(a) 7039 球全半场网格测试：按离网距离分带的进界率对比")
    ax1.legend(loc="upper right", fontsize=8)

    xm = np.arange(len(tot_labels))
    b1 = ax2.bar(xm - 0.18, tot_touch, width=0.34, color="#aec7e8", edgecolor="black", lw=0.6, label="全半场总触球率 (%)")
    b2 = ax2.bar(xm + 0.18, tot_won, width=0.34, color="#2ca02c", edgecolor="black", lw=0.6, label="全半场总进界得分率 (%)")
    for b in (b1, b2):
        for bar in b:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax2.set_xticks(xm, tot_labels, fontsize=8.5)
    ax2.set_ylim(0, 98)
    ax2.set_ylabel("比率 (%)")
    ax2.set_title("(b) 7039 球全半场合成网格总触球率与总进界率")
    ax2.legend(loc="lower right", fontsize=8.5)

    save_fig(fig, "fig8_grid_coverage_comparison")


# ==============================================================================
# Fig 9: Extreme Unseen Serves Stress Test (5 extreme categories x 600 balls)
# ==============================================================================
def make_fig9_extreme_serves():
    p_500 = LOGS / "s5e_plan14_eval/extreme_s5e_500.json"
    p_s5d = LOGS / "s5e_plan14_eval/extreme_s5d_23727.json"
    if not p_500.exists():
        print("[SKIP] fig9_extreme_serves waiting for extreme_s5e_500.json")
        return

    def parse_ext(p):
        d = json.loads(p.read_text(encoding="utf-8"))
        cell = np.array(d["cell"])
        pr = {k: np.array(v) for k, v in d["per_row"].items()}
        done = pr["done"] > 0
        n_c = d["n_cells"]
        touch, won, fell = [], [], []
        for c in range(n_c):
            sel = (cell == c) & done
            touch.append(float((pr["touched"][sel] / pr["done"][sel]).mean() * 100.0) if sel.sum() else 0.0)
            won.append(float((pr["won"][sel] / pr["done"][sel]).mean() * 100.0) if sel.sum() else 0.0)
            fell.append(float((pr["fell"][sel] / pr["done"][sel]).mean() * 100.0) if sel.sum() else 0.0)
        return touch, won, fell

    t_500, w_500, f_500 = parse_ext(p_500)
    cats = [
        "超高吊球\n(apex>5m, 22m/s)",
        "贴网滚网小球\n(离网1.3m, 低弧)",
        "极限大斜线\n(|y|∈[2.15,2.56]m)",
        "高速平快抽球\n(18–23m/s, 低平)",
        "底线压线深球\n(离网5.8–6.65m)",
    ]

    fig, ax = plt.subplots(figsize=(9.5, 4.3), constrained_layout=True)
    x = np.arange(len(cats))
    if p_s5d.exists():
        t_d, w_d, _ = parse_ext(p_s5d)
        w = 0.22
        b1 = ax.bar(x - 1.5 * w, t_d, width=w, color="#c6dbef", edgecolor="black", lw=0.5, label="S5d (23727) 触球率 (%)")
        b2 = ax.bar(x - 0.5 * w, w_d, width=w, color="#6baed6", edgecolor="black", lw=0.5, label="S5d (23727) 回球进界率 (%)")
        b3 = ax.bar(x + 0.5 * w, t_500, width=w, color="#a1d99b", edgecolor="black", lw=0.5, label="S5e_500 (24226) 触球率 (%)")
        b4 = ax.bar(x + 1.5 * w, w_500, width=w, color="#2ca02c", edgecolor="black", lw=0.6, label="S5e_500 (24226) 回球进界率 (%)")
        for bars in (b2, b4):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    else:
        w = 0.32
        b1 = ax.bar(x - w / 2, t_500, width=w, color="#a1d99b", edgecolor="black", lw=0.6, label="S5e_500 触球率 (%)")
        b2 = ax.bar(x + w / 2, w_500, width=w, color="#2ca02c", edgecolor="black", lw=0.6, label="S5e_500 回球进界率 (%)")
        for bar in b2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", fontsize=8, fontweight="bold")

    ax.set_xticks(x, cats, fontsize=8.8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("比率 (%)")
    ax.set_title("五类未见过极端合成发球分布压力测试（每类 600 球，1 ball from ready pose）")
    ax.legend(loc="upper right", fontsize=8.2, ncol=2)

    save_fig(fig, "fig9_extreme_serves_stress_test")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "D:/rl-badminton-dev/_recv_s5b/source/badmintonlab_game")
    make_fig1_s1v4()
    make_fig2_fig3_s2_s3()
    make_fig4_p7_serves()
    make_fig5_s5c_vs_s5d_returns()
    make_fig6_s5e_evolution()
    make_fig7_s5e500_gauntlet()
    make_fig8_rally_dynamics_and_symmetry() if False else make_fig8_rally_and_recovery()
    make_fig8_grid_comparison()
    make_fig9_extreme_serves()
    print("[DONE] All available report figures generated successfully.")
