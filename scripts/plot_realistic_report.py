"""Render advisor-ready Chinese figures for tomorrow's presentation from REAL-SIM-01 outputs."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

TIER_COLORS = {"tier1": "#2563eb", "tier2": "#d97706", "tier3": "#dc2626"}
TIER_CN = {"tier1": "快 Tier1", "tier2": "中 Tier2", "tier3": "慢 Tier3"}


def setup_font():
    p = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if p.exists():
        fm.fontManager.addfont(str(p))
        name = fm.FontProperties(fname=str(p)).get_name()
        plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def plot_standard_k5_timeline(sim_path, out_png):
    data = json.loads(Path(sim_path).read_text())
    eps = data["episodes"]
    cms = data["commits"]
    pulls = data["pulls"]
    transfers = data["transfers"]
    k = data["summary"]["k_agents"]
    # Pick an active window near 25%-55% containing at least one tier3 episode and several commits.
    b_ms = data["summary"]["budget_ms"]
    win_len = 180_000  # 3 minutes
    best_lo = int(0.20 * b_ms)
    best_score = -1
    for frac in np.linspace(0.10, 0.72, 25):
        lo = int(frac * b_ms)
        hi = lo + win_len
        n_c = sum(1 for c in cms if lo <= c["commit_ms"] <= hi)
        n_t3 = sum(
            1
            for e in eps
            if e["tier"] == "tier3" and e["finish_ms"] > lo and e["start_ms"] < hi
        )
        score = n_c + 3 * min(n_t3, 2)
        if score > best_score:
            best_score = score
            best_lo = lo
    lo, hi = best_lo, best_lo + win_len

    def to_s(ms):
        return (ms - lo) / 1000.0

    span_s = win_len / 1000.0

    fig, (ax_srv, ax_lane) = plt.subplots(
        2, 1, figsize=(13.6, 6.4), sharex=True,
        gridspec_kw={"height_ratios": [0.95, 1.9], "hspace": 0.14},
    )
    fig.patch.set_facecolor("white")

    # Top server commit timeline
    ax_srv.set_ylim(-1.15, 1.25)
    ax_srv.set_yticks([])
    ax_srv.tick_params(axis="x", bottom=False, labelbottom=False)
    for sp in ("top", "right", "left", "bottom"):
        ax_srv.spines[sp].set_visible(False)
    ax_srv.annotate("", xy=(span_s + 2, 0), xytext=(-1, 0),
                    arrowprops=dict(arrowstyle="-|>", lw=2.3, color="#0f172a"), zorder=2)
    ax_srv.set_title(
        "① 云端时间轴（从左往右：数据包经 100/20/5 Mbps 上行到达后立刻入库，非 0 延迟）",
        loc="left", fontsize=9.8, color="#0f172a", pad=8,
    )

    in_cms = [c for c in cms if lo <= c["commit_ms"] <= hi]
    levels = [0.46, -0.48, 0.92, -0.92]
    placed = {lv: -1e9 for lv in levels}
    for c in in_cms:
        x = to_s(c["commit_ms"])
        col = TIER_COLORS[c["tier"]]
        ax_srv.scatter([x], [0], s=82, color=col, edgecolor="white", lw=1.2, zorder=5)
        lv = next((cand for cand in levels if x - placed[cand] >= 16.0),
                  max(levels, key=lambda lv_: x - placed[lv_]))
        placed[lv] = x
        sign = 1 if lv > 0 else -1
        ax_srv.plot([x, x], [0, lv - sign * 0.05], color=col, lw=0.95, zorder=3)
        lbl = f"v{c['version']} A{c['agent']} (τ={c['tau_commit']})"
        ax_srv.text(
            x, lv, lbl, ha="center", va="bottom" if sign > 0 else "top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.14", fc="#f8fafc", ec=col, lw=0.65), zorder=6,
        )

    # Bottom swimlanes: Download (purple), Compute+Env (tier color), Uplink (green), Idle (blank)
    tiers_list = data["summary"]["partition"]["tier_names"]
    y_map = {i + 1: k - 1 - i for i in range(k)}
    for e in eps:
        if e["finish_ms"] < lo or e["launch_ms"] > hi:
            continue
        y = y_map[e["agent"]]
        # Downlink pull bar
        if e["download_ms"] > 0:
            x0, x1 = max(0.0, to_s(e["launch_ms"])), min(span_s, to_s(e["start_ms"]))
            if x1 > x0:
                ax_lane.barh(y, x1 - x0, left=x0, height=0.52, color="#7c3aed",
                             alpha=0.72, edgecolor="#5b21b6", lw=0.5, zorder=3)
        # Compute + Env bar
        x0, x1 = max(0.0, to_s(e["start_ms"])), min(span_s, to_s(e["finish_ms"]))
        col = TIER_COLORS[e["tier"]]
        if x1 > x0:
            if e["valid"]:
                ax_lane.barh(y, x1 - x0, left=x0, height=0.52, color=col, alpha=0.30,
                             edgecolor=col, lw=1.0, zorder=2)
            else:
                ax_lane.barh(y, x1 - x0, left=x0, height=0.52, color="#e2e8f0", alpha=0.75,
                             edgecolor="#94a3b8", lw=0.65, ls="--", zorder=1)
    # Non-blocking uplink bars (shifted slightly above lane center to show overlap with next task!)
    for tr in transfers:
        if tr["direction"] != "up" or tr["end_ms"] < lo or tr["start_ms"] > hi:
            continue
        y = y_map[tr["agent"]]
        x0, x1 = max(0.0, to_s(tr["start_ms"])), min(span_s, to_s(tr["end_ms"]))
        ax_lane.barh(y + 0.30, max(0.45, x1 - x0), left=x0, height=0.14,
                     color="#16a34a", edgecolor="#14532d", lw=0.4, zorder=4)
        cx = to_s(tr["end_ms"])
        if 0 <= cx <= span_s:
            ax_lane.plot([cx, cx], [y + 0.30, k - 0.35], color="#16a34a", lw=0.7, ls=":",
                         alpha=0.65, zorder=1)

    ax_lane.set_yticks([y_map[i + 1] for i in range(k)])
    ax_lane.set_yticklabels([f"A{i+1}（{TIER_CN[tiers_list[i]]}）" for i in range(k)], fontsize=9.8)
    ax_lane.set_ylim(-0.6, k - 0.3)
    ax_lane.set_xlim(-2, span_s + 3)
    ax_lane.set_xlabel(
        f"虚拟墙钟时间（相对 {lo/60000:.1f} 分钟起点，秒；"
        "含真实 7B token + KV-Cache + 环境步时 + 抖动 + 网络）",
        fontsize=10.0,
    )
    ax_lane.set_title(
        "② 五端并发泳道（紫=7.73MB 下行拉取，彩=本地算题+环境步时，绿条=后台非阻塞 1.44MB 上行）",
        loc="left", fontsize=9.6, color="#0f172a", pad=6,
    )
    ax_lane.spines["top"].set_visible(False)
    ax_lane.spines["right"].set_visible(False)
    ax_lane.grid(axis="x", color="#e2e8f0", lw=0.65, zorder=0)

    handles = [
        mpatches.Patch(color="#7c3aed", alpha=0.8, label="下行增量拉取 (7.73 MB)"),
        mpatches.Patch(color=TIER_COLORS["tier1"], alpha=0.45, label="快端成功执行 (100 Mbps)"),
        mpatches.Patch(color=TIER_COLORS["tier2"], alpha=0.45, label="中端成功执行 (20 Mbps)"),
        mpatches.Patch(color=TIER_COLORS["tier3"], alpha=0.45, label="慢端成功执行 (5 Mbps)"),
        mpatches.Patch(color="#16a34a", label="后台非阻塞上行 (1.44 MB)"),
        mpatches.Patch(facecolor="#e2e8f0", edgecolor="#94a3b8", ls="--", label="失败/无上传"),
    ]
    ax_lane.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22),
                   ncol=3, frameon=False, fontsize=8.6)
    _ = pulls
    fig.suptitle(
        "完整真实异步场景 · 标准三档异构主实验 K=5 时间轴切片（不含 TTT 耗时，纯 STM 口径）",
        fontsize=12.6, fontweight="bold", y=0.975, color="#0f172a",
    )
    fig.subplots_adjust(left=0.11, right=0.97, top=0.88, bottom=0.19)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_disconnect_burst(sim_path, dec22_fadd_path, out_png):
    data = json.loads(Path(sim_path).read_text())
    s = data["summary"]
    cms = data["commits"]
    eps = data["episodes"]
    off_wins = s["offline_windows"]
    # Pick the agent whose offline window produced the highest buffered tau.
    best_c = max((c for c in cms if c["was_offline_buffered"]), key=lambda c: c["tau_commit"])
    ag = best_c["agent"]
    win_s, win_e = next(
        (ws, we) for ws, we in off_wins[str(ag)] if ws <= best_c["finish_ms"] < we
    )
    lo = max(0, win_s - 60_000)
    hi = min(s["total_wall_ms"], win_e + 120_000)

    def to_m(ms):
        return (ms - lo) / 60_000.0

    fig, (ax_tl, ax_hist) = plt.subplots(
        1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.22},
    )
    fig.patch.set_facecolor("white")

    # Left: focused swimlane around the disconnected node + reconnection burst
    k = s["k_agents"]
    tiers_list = s["partition"]["tier_names"]
    y_map = {i + 1: k - 1 - i for i in range(k)}
    ax_tl.axvspan(to_m(win_s), to_m(win_e), color="#fecaca", alpha=0.45, zorder=0)
    ax_tl.axvline(to_m(win_e), color="#dc2626", lw=1.6, ls="--", zorder=2)

    for e in eps:
        if e["finish_ms"] < lo or e["start_ms"] > hi:
            continue
        y = y_map[e["agent"]]
        x0, x1 = max(0.0, to_m(e["start_ms"])), min(to_m(hi), to_m(e["finish_ms"]))
        col = TIER_COLORS[e["tier"]]
        ax_tl.barh(y, max(0.01, x1 - x0), left=x0, height=0.52,
                   color=col if e["valid"] else "#cbd5e1",
                   alpha=0.55 if e["valid"] else 0.45, edgecolor="none", zorder=2)

    # Mark commits arriving on server; highlight offline-buffered reconnect burst!
    for c in cms:
        if lo <= c["commit_ms"] <= hi:
            y = y_map[c["agent"]]
            x = to_m(c["commit_ms"])
            if c["was_offline_buffered"]:
                ax_tl.scatter([x], [y], s=76, color="#7f1d1d", edgecolor="#fef2f2",
                              lw=1.1, marker="D", zorder=6)
            else:
                ax_tl.scatter([x], [y], s=26, color=TIER_COLORS[c["tier"]],
                              edgecolor="white", lw=0.6, zorder=4)

    y_ag = y_map[ag]
    ax_tl.text(
        (to_m(win_s) + to_m(win_e)) / 2, k - 0.15,
        f"A{ag} 断网离线 {(win_e-win_s)/60000:.1f} 分钟\n（沿用旧缓存做题并积压包）",
        ha="center", va="bottom", fontsize=7.6, color="#991b1b", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff1f2", ec="#fca5a5", lw=0.7),
        zorder=7,
    )
    ax_tl.annotate(
        f"重连批量回传!\n最高 τ={best_c['tau_commit']}",
        xy=(to_m(best_c["commit_ms"]), y_ag),
        xytext=(to_m(best_c["commit_ms"]) + 0.35, min(k - 0.8, y_ag + 1.6)),
        fontsize=8.2, fontweight="bold", color="#7f1d1d",
        arrowprops=dict(arrowstyle="->", color="#7f1d1d", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.2", fc="#fef2f2", ec="#991b1b", lw=0.8),
        zorder=7,
    )
    ax_tl.set_yticks([y_map[i + 1] for i in range(k)])
    ax_tl.set_yticklabels([f"A{i+1}({TIER_CN[tiers_list[i]][0]})" for i in range(k)], fontsize=8.8)
    ax_tl.set_ylim(-0.6, k + 2.35)
    ax_tl.set_xlim(0, to_m(hi))
    ax_tl.set_xlabel("窗口相对时间（分钟，从左往右）", fontsize=10)
    ax_tl.set_title(
        f"① K={k} 断网重连切片（菱形 = 重连后批量回传的积压包）", loc="left", fontsize=10, pad=10
    )
    ax_tl.spines["top"].set_visible(False)
    ax_tl.spines["right"].set_visible(False)
    ax_tl.grid(axis="x", color="#e2e8f0", lw=0.6)

    # Right: staleness distribution comparison (old minimal vs new full realistic disconnect)
    new_taus = [c["tau_commit"] for c in cms]
    old_taus = []
    if dec22_fadd_path and Path(dec22_fadd_path).exists():
        old_cms = [
            json.loads(line) for line in Path(dec22_fadd_path).read_text().splitlines()
        ]
        old_taus = [c["members"][0]["tau_commit"] for c in old_cms]
    max_t = max(max(new_taus), max(old_taus) if old_taus else 1, 80)
    bins = np.linspace(0, max_t + 2, 26)
    if old_taus:
        ax_hist.hist(old_taus, bins=bins, alpha=0.55, color="#64748b",
                     label=f"旧精简版 RUN-01 (K=5, 无断网, max={max(old_taus)})", density=True)
    ax_hist.hist(new_taus, bins=bins, alpha=0.68, color="#dc2626",
                 label=f"新完整版 K={k} (20%断网, max={max(new_taus)}, ≥50有{s['tau_ge_50']}包)",
                 density=True)
    ax_hist.axvspan(
        50, 80, color="#fef3c7", alpha=0.6, zorder=0, label="目标高陈旧度区 (τ=50–80)"
    )
    ax_hist.annotate(
        f"断网积压峰\n{s['tau_ge_50']} 包 ≥50\n(max={max(new_taus)})",
        xy=(71, 0.0045), xytext=(55, 0.085),
        fontsize=8.0, fontweight="bold", color="#991b1b", ha="center",
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.2", fc="#fef2f2", ec="#dc2626", lw=0.8),
    )
    ax_hist.set_xlabel("提交时版本差 / 陈旧度 τ", fontsize=10)
    ax_hist.set_ylabel("密度", fontsize=10)
    ax_hist.set_title(
        "② 陈旧度 τ 分布对比：真实断网自然涌现 τ=50–80", loc="left", fontsize=10, pad=10
    )
    ax_hist.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)
    ax_hist.grid(axis="y", color="#e2e8f0", lw=0.6)

    fig.suptitle(
        "断网重连压力场景验证：离线沿用旧缓存 + 重连批量回传产生高陈旧度 τ",
        fontsize=12.6, fontweight="bold", y=0.98, color="#0f172a",
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.14)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_scenarios_dashboard(report_path, out_png):
    rep = json.loads(Path(report_path).read_text())
    sm = rep["summaries"]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    fig.patch.set_facecolor("white")

    # (a) Async vs Sync speedup across K=5, 10, 20
    ax = axes[0, 0]
    ks = [5, 10, 20]
    x = np.arange(len(ks))
    a_min = [sm[f"standard_K{k}_no_ttt"]["total_wall_min"] for k in ks]
    s_min = [sm[f"standard_K{k}_sync"]["total_wall_min"] for k in ks]
    w = 0.34
    ax.bar(x - w / 2, s_min, width=w, color="#94a3b8", label="同步屏障 Sync（等活跃节点）")
    ax.bar(x + w / 2, a_min, width=w, color="#2563eb", label="完整异步 Async（无阻塞）")
    for i, k in enumerate(ks):
        sp = rep["speedups"][f"K{k}"]
        ax.text(i, max(s_min[i], a_min[i]) * 1.03, f"加速 {sp:.2f}×", ha="center",
                fontsize=9, fontweight="bold", color="#1e40af")
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}\n(500题)" for k in ks])
    ax.set_ylim(0, max(s_min) * 1.18)
    ax.set_ylabel("虚拟总墙钟时间（分钟）")
    ax.set_title(
        "(a) 相对同步屏障 Sync 的真实墙钟加速", loc="left", fontsize=10.5, fontweight="bold"
    )
    ax.legend(fontsize=8.2, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e2e8f0", lw=0.6)

    # (b) Balanced quota vs equal-count split tail utilization
    ax = axes[0, 1]
    bal = sm["standard_K5_no_ttt"]
    eq = sm["standard_K5_equal_split"]
    ag_x = np.arange(5)
    bal_end = [t / bal["budget_ms"] * 100 for t in bal["agent_ends_ms"]]
    eq_end = [t / eq["budget_ms"] * 100 for t in eq["agent_ends_ms"]]
    ax.bar(ag_x - 0.18, eq_end, width=0.34, color="#f97316", alpha=0.85,
           label=f"机械均分 (T1/TK={eq['t1_over_tk']*100:.1f}%)")
    ax.bar(ag_x + 0.18, bal_end, width=0.34, color="#0891b2", alpha=0.9,
           label=f"吞吐配额平衡 (T1/TK={bal['t1_over_tk']*100:.1f}%)")
    ax.set_xticks(ag_x)
    ax.set_xticklabels(["A1\n快", "A2\n快", "A3\n中", "A4\n中", "A5\n慢"])
    ax.set_ylim(0, 118)
    ax.set_ylabel("各端完工时刻 / 总预算 (%)")
    ax.set_title(
        "(b) 吞吐配额平衡 vs 机械均分（K=5）", loc="left", fontsize=10.5, fontweight="bold"
    )
    ax.legend(fontsize=8.2, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e2e8f0", lw=0.6)

    # (c) KV-Cache reuse vs full recompute (real 12-18 step ALFWorld games)
    ax = axes[1, 0]
    t15 = rep["typical_15_step"]
    tnames = ["tier1", "tier2", "tier3"]
    tx = np.arange(3)
    kv_s = [t15[t]["kv_total_s"] for t in tnames]
    fl_s = [t15[t]["full_total_s"] for t in tnames]
    ax.bar(
        tx - 0.18, fl_s, width=0.34, color="#cbd5e1", edgecolor="#475569",
        label="无跨步 KV-Cache（全重算）",
    )
    ax.bar(tx + 0.18, kv_s, width=0.34, color="#7c3aed", label="启用跨步 KV-Cache（真实 LCP）")
    for i in range(3):
        ax.text(
            i + 0.18, kv_s[i] + 3, f"{kv_s[i]:.1f}s", ha="center", fontsize=8.2, color="#4c1d95"
        )
        ax.text(
            i - 0.18, fl_s[i] + 3, f"{fl_s[i]:.1f}s", ha="center", fontsize=8.0, color="#334155"
        )
    ax.set_xticks(tx)
    ax.set_xticklabels([
        "Tier 1 (4090)\n100 Mbps",
        "Tier 2 (4060/Orin)\n20 Mbps",
        "Tier 3 (Orin NX降频)\n5 Mbps",
    ])
    ax.set_ylim(0, max(fl_s) * 1.18)
    ax.set_ylabel("单题典型总耗时（秒，不含 TTT）")
    ax.set_title(
        "(c) 真实 12–18 步题三档耗时（含环境+下行）",
        loc="left", fontsize=10.5, fontweight="bold",
    )
    ax.legend(fontsize=8.2, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e2e8f0", lw=0.6)

    # (d) Worst-case Pick2-to-slow coupling & 5-scenario max tau overview
    ax = axes[1, 1]
    labels = ["标准 K=10", "高冲突 K=10", "Pick2绑慢 K=10", "断网 K=10", "断网 K=20"]
    keys = ["standard_K10_no_ttt", "burst_clean_K10", "worstcase_pick2_K10",
            "disconnect_K10_1000", "disconnect_K20_1000"]
    sx = np.arange(len(keys))
    p90 = [sm[k]["tau_p90"] for k in keys]
    mx = [sm[k]["tau_max"] for k in keys]
    p2_med = [sm[k]["by_task_tau"].get("Pick2", {}).get("mean", 0.0) for k in keys]
    ax.bar(sx - 0.24, p90, width=0.22, color="#0ea5e9", label="全部包 τ P90")
    ax.bar(sx, p2_med, width=0.22, color="#f59e0b", label="Pick2 均值 τ")
    ax.bar(sx + 0.24, mx, width=0.22, color="#dc2626", label="全部包最大 τ")
    for i, v in enumerate(mx):
        ax.text(i + 0.24, v + 1.5, f"{v}", ha="center", fontsize=8, color="#991b1b")
    ax.set_xticks(sx)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylim(0, max(mx) * 1.16)
    ax.set_ylabel("陈旧度 / 版本差 τ")
    ax.set_title("(d) 五类压力场景的陈旧度 τ 对比", loc="left", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#e2e8f0", lw=0.6)

    fig.suptitle(
        "完整真实异步仿真汇总（基于 3,553 题真实 7B 轨迹回放，纯 STM 无长期记忆）",
        fontsize=13, fontweight="bold", y=0.975, color="#0f172a",
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.90, bottom=0.09, hspace=0.35, wspace=0.22)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_real_fadd_motivation(fadd_dir, ref_dir, out_png):
    """Plot completed audited RUN-01 F-add (3,553 train) per-class gains & Pick2 regression."""
    eps = [
        json.loads(line) for line in (Path(fadd_dir) / "episodes.jsonl").read_text().splitlines()
    ]
    ref = {}
    for i in range(3553):
        r = json.loads((Path(ref_dir) / f"{i:04}.json").read_text())
        ref[r["game"]] = r["success"]
    tasks = ["Clean", "Heat", "Cool", "Look", "Pick", "Pick2"]
    r_pct, a_pct, diff_pp = [], [], []
    for t in tasks:
        sub = [e for e in eps if e["task"] == t]
        rw = sum(ref[e["game"]] for e in sub) / len(sub) * 100
        aw = sum(e["success"] for e in sub) / len(sub) * 100
        r_pct.append(rw)
        a_pct.append(aw)
        diff_pp.append(aw - rw)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.patch.set_facecolor("white")
    x = np.arange(len(tasks))
    ax1.bar(x - 0.18, r_pct, width=0.34, color="#94a3b8", label="原版冻结参考 (34.45%)")
    ax1.bar(x + 0.18, a_pct, width=0.34, color="#2563eb", label="最简单共享版 F-add (46.27%)")
    for i, d in enumerate(diff_pp):
        col = "#15803d" if d > 0 else "#dc2626"
        top_y = max(r_pct[i], a_pct[i]) + 1.8
        ax1.text(i + 0.18 if d > 0 else i, top_y, f"{d:+.1f}pp", ha="center",
                 fontsize=8.2, fontweight="bold", color=col)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=9.8)
    ax1.set_ylabel("在线成功率 (%)")
    ax1.set_ylim(0, 92)
    ax1.set_title(
        "① 分类别对比：Clean 暴涨 +29.7pp，唯独难任务 Pick2 退步 -3.1pp", loc="left", fontsize=9.8
    )
    ax1.legend(fontsize=8.5, frameon=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color="#e2e8f0", lw=0.6)

    # Per-window online progression
    B = 17710051
    wr, wa, wd = [], [], []
    for wi in range(5):
        lo, hi = wi * B // 5, (wi + 1) * B // 5
        sub = [e for e in eps if (lo < e["finish_ms"] <= hi) or (wi == 0 and e["finish_ms"] == 0)]
        rv = sum(ref[e["game"]] for e in sub) / len(sub) * 100
        av = sum(e["success"] for e in sub) / len(sub) * 100
        wr.append(rv)
        wa.append(av)
        wd.append(av - rv)
    wx = np.arange(5)
    ax2.plot(wx, wr, marker="o", color="#64748b", lw=2.0, label="同批题冻结参考")
    ax2.plot(wx, wa, marker="s", color="#2563eb", lw=2.2, label="F-add 在线表现")
    for i, d in enumerate(wd):
        ax2.text(i, wa[i] + 1.4, f"{d:+.1f}pp", ha="center", fontsize=8.0, color="#1d4ed8")
    ax2.set_xticks(wx)
    ax2.set_xticklabels(["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"])
    ax2.set_ylabel("分窗在线成功率 (%)")
    ax2.set_ylim(25, 58)
    ax2.set_title("② 全程 5 个时间窗曲线（均保持正向）", loc="left", fontsize=9.8)
    ax2.legend(fontsize=8.5, frameon=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", color="#e2e8f0", lw=0.6)

    fig.suptitle(
        "已跑完留档的真实 7B 全量 3,553 题 F-add 结果"
        "（注：属精简时钟 1:2:4/无网络对照，待补 F-local 归因）",
        fontsize=11.6, fontweight="bold", y=0.98, color="#0f172a",
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.85, bottom=0.13, wspace=0.22)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim-dir", type=Path, default=Path("outputs/dec23/realsim"))
    p.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = p.parse_args()
    setup_font()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_standard_k5_timeline(
        args.sim_dir / "standard_K5_no_ttt.json",
        args.out_dir / "realsim_01_timeline_standard_K5.png",
    )
    plot_disconnect_burst(
        args.sim_dir / "disconnect_K20_1000.json",
        Path("outputs/dec22/dev_seed0_fullvocab/F-add/commits.jsonl"),
        args.out_dir / "realsim_02_disconnect_burst_tau.png",
    )
    plot_scenarios_dashboard(
        args.sim_dir / "report.json",
        args.out_dir / "realsim_03_scenarios_and_speedup.png",
    )
    plot_real_fadd_motivation(
        Path("outputs/dec22/dev_seed0_fullvocab/F-add"),
        Path("outputs/dec20/reference3553"),
        args.out_dir / "realsim_04_dec22_real_fadd_summary.png",
    )
    print("RENDERED ALL 4 FIGURES TO", args.out_dir)


if __name__ == "__main__":
    main()
