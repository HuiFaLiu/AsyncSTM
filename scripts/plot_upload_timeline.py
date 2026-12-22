"""Export and plot a left-to-right virtual wall-clock timeline of node parameter uploads.

Works for both small development runs (e.g., 30-game outputs/dec20/F-add, annotating each
upload directly along a single horizontal timeline) and full 3,553-game runs (dense event ticks
plus a cumulative global version curve).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

AGENT_COLORS = {
    1: "#2563eb",  # A1 fast (blue)
    2: "#0891b2",  # A2 fast (cyan)
    3: "#d97706",  # A3 mid (amber)
    4: "#ea580c",  # A4 mid (orange)
    5: "#dc2626",  # A5 slow (red)
}

TIER_LABELS = {1: "快", 2: "快", 3: "中", 4: "中", 5: "慢"}


def configure_cjk_font():
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
    ]
    for path in candidates:
        p = Path(path)
        if p.exists():
            fm.fontManager.addfont(str(p))
            name = fm.FontProperties(fname=str(p)).get_name()
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    plt.rcParams["axes.unicode_minus"] = False
    return "DejaVu Sans"


def load_timeline_data(run_dir):
    run_dir = Path(run_dir)
    episodes = [json.loads(line) for line in (run_dir / "episodes.jsonl").read_text().splitlines()]
    commits = [json.loads(line) for line in (run_dir / "commits.jsonl").read_text().splitlines()]
    cuts = [json.loads(p.read_text()) for p in (run_dir / "cuts").glob("*.json")]
    by_pct = {}
    for c in cuts:
        if c["agent"] in (0, 1):
            by_pct[str(c["percent"])] = c["cut_ms"]
    budget_ms = by_pct.get("100", max(e["finish_ms"] for e in episodes))
    end_ms = max(e["finish_ms"] for e in episodes)
    by_pid = {e["packet_id"]: e for e in episodes if e.get("packet_id")}

    uploads = []
    for c in commits:
        for m in c["members"]:
            ep = by_pid[m["packet_id"]]
            uploads.append(dict(
                version=c["after"],
                commit_ms=c["commit_ms"],
                agent=m["agent"],
                packet_id=m["packet_id"],
                task=ep["task"],
                start_ms=ep["start_ms"],
                finish_ms=ep["finish_ms"],
                base=m["base"],
                tau_commit=m["tau_commit"],
                multiplier=c["multiplier"],
                step_norm=c["step_norm"],
                state_norm=c["state_norm"],
            ))
    uploads.sort(key=lambda r: (r["commit_ms"], r["version"]))
    agents = sorted({e["agent"] for e in episodes})
    return episodes, uploads, agents, by_pct, budget_ms, end_ms


def write_uploads_csv(uploads, csv_path):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "version", "commit_ms", "agent", "packet_id", "task",
        "start_ms", "finish_ms", "base", "tau_commit",
        "multiplier", "step_norm", "state_norm",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(uploads)


def plot_timeline(run_dir, out_png, title=None):
    configure_cjk_font()
    episodes, uploads, agents, by_pct, budget_ms, end_ms = load_timeline_data(run_dir)
    if max(budget_ms, end_ms) >= 300000:
        unit_scale, unit_label = 60000.0, "分钟"
    else:
        unit_scale, unit_label = 1000.0, "秒"
    x_max = max(budget_ms, end_ms) * 1.04 / unit_scale
    sparse = len(uploads) <= 35

    fig, (ax_line, ax_lane) = plt.subplots(
        2, 1,
        figsize=(13.5, 6.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.35], "hspace": 0.14},
    )
    fig.patch.set_facecolor("white")

    # Shared virtual-time cut lines (0/20/40/60/80/100%).
    for pct_s in ("0", "20", "40", "60", "80", "100"):
        if pct_s not in by_pct:
            continue
        xv = by_pct[pct_s] / unit_scale
        for ax in (ax_line, ax_lane):
            ax.axvline(xv, color="#cbd5e1", linestyle="--", linewidth=0.9, zorder=0)
        ax_line.text(
            xv, 1.03, f"{pct_s}%",
            ha="center", va="bottom", fontsize=8.5, color="#64748b",
            transform=ax_line.get_xaxis_transform(),
        )

    # Top panel: single left-to-right master upload timeline.
    ax_line.tick_params(axis="x", bottom=False, labelbottom=False)
    if sparse:
        ax_line.set_ylim(-1.68, 1.72)
        ax_line.set_yticks([])
        for sp in ("top", "right", "left", "bottom"):
            ax_line.spines[sp].set_visible(False)
        ax_line.annotate(
            "", xy=(x_max, 0.0), xytext=(0.0, 0.0),
            arrowprops=dict(arrowstyle="-|>", lw=2.3, color="#0f172a"),
            zorder=2,
        )
        # De-collide callout boxes using alternating tiers and wider horizontal spacing.
        label_levels = [0.36, -0.38, 0.88, -0.90, 1.38, -1.38]
        placed_x = {lv: -1e9 for lv in label_levels}
        min_gap = x_max * 0.138
        for idx, u in enumerate(uploads):
            xu = u["commit_ms"] / unit_scale
            color = AGENT_COLORS.get(u["agent"], "#334155")
            ax_line.scatter(
                [xu], [0.0], s=86, color=color, edgecolor="white",
                linewidth=1.3, zorder=4,
            )
            chosen = None
            for offset in range(len(label_levels)):
                cand = label_levels[(idx + offset) % len(label_levels)]
                if xu - placed_x[cand] >= min_gap:
                    chosen = cand
                    break
            if chosen is None:
                chosen = max(label_levels, key=lambda lv: xu - placed_x[lv])
            placed_x[chosen] = xu
            va = "bottom" if chosen > 0 else "top"
            sign = 1.0 if chosen > 0 else -1.0
            ax_line.plot([xu, xu], [0.0, chosen - sign * 0.05], color=color, lw=1.0,
                         alpha=0.85, zorder=3)
            txt = f"v{u['version']} A{u['agent']} ({xu:.1f}s)\nτ={u['tau_commit']} · {u['task']}"
            ax_line.text(
                xu, chosen - sign * 0.02, txt,
                ha="center", va=va, fontsize=7.4, color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.18", fc="#f8fafc", ec=color, lw=0.75, alpha=0.96),
                zorder=5,
            )
        ax_line.set_title("① 统一虚拟墙钟时间轴（从左往右，每个圆点 = 1 次参数上传提交）",
                          loc="left", fontsize=9.4, color="#334155", pad=16)
    else:
        # Dense run: cumulative version step curve + colored upload rug ticks along baseline.
        xs = [0.0] + [u["commit_ms"] / unit_scale for u in uploads]
        ys = [0] + [u["version"] for u in uploads]
        ax_line.step(xs, ys, where="post", color="#0f172a", linewidth=1.6, zorder=3)
        ax_line.fill_between(xs, ys, step="post", color="#cbd5e1", alpha=0.25, zorder=1)
        ax_line.set_ylabel("全局版本 v", fontsize=10, color="#0f172a")
        ax_line.spines["top"].set_visible(False)
        ax_line.spines["right"].set_visible(False)
        v_max = max(ys) if ys else 1
        ax_line.set_ylim(-v_max * 0.14, v_max * 1.12)
        ax_line.axhline(0, color="#0f172a", lw=1.0, zorder=2)
        for a in agents:
            au = [u["commit_ms"] / unit_scale for u in uploads if u["agent"] == a]
            if au:
                ax_line.set_title("① 全局版本号演化与各节点上传刻度（密集模式）",
                          loc="left", fontsize=9.4, color="#334155", pad=16)
        ax_line.eventplot(
                    [au], lineoffsets=-v_max * 0.07, linelengths=v_max * 0.11,
                    colors=[AGENT_COLORS.get(a, "#334155")], linewidths=0.7, alpha=0.85,
                )

    # Bottom panel: 5 per-agent swimlanes aligned to the exact same virtual clock.
    n_agents = len(agents)
    y_map = {a: n_agents - 1 - i for i, a in enumerate(agents)}
    for ep in episodes:
        y = y_map[ep["agent"]]
        x0 = ep["start_ms"] / unit_scale
        w = (ep["finish_ms"] - ep["start_ms"]) / unit_scale
        color = AGENT_COLORS.get(ep["agent"], "#475569")
        if ep["valid"]:
            ax_lane.barh(
                y, w, left=x0, height=0.46,
                color=color, alpha=0.20, edgecolor=color, linewidth=0.8, zorder=2,
            )
        else:
            ax_lane.barh(
                y, w, left=x0, height=0.46,
                color="#e2e8f0", alpha=0.55, edgecolor="#94a3b8",
                linewidth=0.6, linestyle=":", zorder=1,
            )

    for u in uploads:
        y = y_map[u["agent"]]
        xu = u["commit_ms"] / unit_scale
        color = AGENT_COLORS.get(u["agent"], "#334155")
        if sparse:
            ax_lane.scatter(
                [xu], [y], s=74, color=color, edgecolor="white",
                linewidth=1.1, zorder=5,
            )
            # Connect upload moment straight up toward the unified timeline above.
            ax_lane.plot([xu, xu], [y + 0.06, n_agents - 0.35],
                         color=color, lw=0.75, ls=":", alpha=0.6, zorder=1)
        else:
            ax_lane.vlines(xu, y - 0.25, y + 0.25, color=color, lw=0.75, alpha=0.8, zorder=4)

    ax_lane.set_yticks([y_map[a] for a in agents])
    ax_lane.set_yticklabels([f"A{a}（{TIER_LABELS.get(a, '')}）" for a in agents], fontsize=9.8)
    ax_lane.set_ylim(-0.6, n_agents - 0.4)
    ax_lane.set_xlim(-x_max * 0.015, x_max * 1.015)
    ax_lane.set_xlabel(f"虚拟墙钟时间（{unit_label}，从左往右）", fontsize=10.5, color="#0f172a")
    ax_lane.spines["top"].set_visible(False)
    ax_lane.spines["right"].set_visible(False)
    ax_lane.grid(axis="x", color="#e2e8f0", lw=0.6, zorder=0)

    handles = [
        mpatches.Patch(color=AGENT_COLORS[a], label=f"A{a}（{TIER_LABELS.get(a, '')}）上传")
        for a in agents if a in AGENT_COLORS
    ] + [
        mpatches.Patch(
            facecolor="#e2e8f0", edgecolor="#94a3b8", linestyle=":", label="失败/无上传",
        ),
    ]
    ax_lane.set_title("② 五节点执行泳道（淡色条 = 每题耗时，圆点连线 = 上传到主轴的提交时刻）",
                      loc="left", fontsize=9.2, color="#334155", pad=4)
    ax_lane.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22),
        ncol=min(6, len(handles)), frameon=False, fontsize=8.8,
    )

    run_label = title or f"{Path(run_dir).name} 各节点参数上传时间轴（共 {len(uploads)} 次提交）"
    fig.suptitle(run_label, fontsize=12.8, fontweight="bold", y=0.985, color="#0f172a")
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.16)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return dict(
        run=str(run_dir),
        episodes=len(episodes),
        uploads=len(uploads),
        budget_ms=budget_ms,
        end_ms=end_ms,
        out_png=str(out_png),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--out-png", type=Path, required=True)
    p.add_argument("--out-csv", type=Path, default=None)
    p.add_argument("--title", default=None)
    args = p.parse_args()
    _, uploads, _, _, _, _ = load_timeline_data(args.run_dir)
    if args.out_csv is not None:
        write_uploads_csv(uploads, args.out_csv)
    info = plot_timeline(args.run_dir, args.out_png, title=args.title)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
