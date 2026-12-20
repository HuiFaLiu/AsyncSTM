"""Read the shared project status or claim work. Standard library only, no job control."""
import argparse
import json
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def command(*args, cwd=ROOT):
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=6)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"{args[0]} exited {result.returncode}")
    return result.stdout.strip()


def locations():
    # Linked worktrees share one server ledger and the primary checkout's run records.
    git_dir = command("git", "rev-parse", "--git-common-dir")
    path = command("git", "worktree", "list", "--porcelain", "-z").split("\0", 1)[0]
    return Path(path.removeprefix("worktree ")), (ROOT / git_dir).resolve() / "asyncstm"


def git_state(root):
    branch = command("git", "branch", "--show-current", cwd=root) or "DETACHED"
    sha = command("git", "rev-parse", "--short", "HEAD", cwd=root)
    dirty = command("git", "--no-optional-locks", "status", "--porcelain", cwd=root)
    return f"{branch} @ {sha}  待处理条目 {len(dirty.splitlines())}  {root}"


def read_ledger(folder):
    path = folder / "tasks.json"
    if not path.exists():
        return {"active": {}, "recent": []}
    return json.loads(path.read_text(encoding="utf8"))


def scope_path(text):
    path = Path(text)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("使用仓库内的文件或目录相对路径")
    return str(path)


def edit(folder, args):
    import fcntl
    from tempfile import NamedTemporaryFile

    if not re.fullmatch(r"[A-Z][A-Z0-9_-]*", args.task):
        raise ValueError("任务号应使用大写字母、数字、下划线或连字符")
    if not args.owner.strip() or not args.note.strip():
        raise ValueError("负责人和交接说明均不能为空")
    folder.mkdir(mode=0o700, exist_ok=True)
    with (folder / "tasks.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = read_ledger(folder)
        active = ledger["active"]
        old = active.get(args.task)
        if args.action == "claim":
            if old:
                raise ValueError(f"{args.task} 已由 {old['owner']} 认领")
            scopes = [scope_path(s) for s in args.scope]
            for task, entry in active.items():
                for a in map(Path, scopes):
                    for b in map(Path, entry["scope"]):
                        if a == b or a in b.parents or b in a.parents:
                            raise ValueError(f"{a} 与 {task} 的 {b} 冲突，负责人 {entry['owner']}")
        else:
            if not old or old["owner"] != args.owner:
                raise ValueError("任务未认领或负责人不符，先核对当前任务")
            scopes = old["scope"]
        record = dict(
            task=args.task,
            action=args.action,
            owner=args.owner,
            scope=scopes,
            time=now(),
            note=args.note,
            checkout=git_state(ROOT),
        )
        if args.action == "release":
            del active[args.task]
            ledger["recent"] = (ledger["recent"] + [record])[-5:]
        else:
            active[args.task] = record
        with NamedTemporaryFile(mode="w", encoding="utf8", dir=folder, delete=False) as tmp:
            json.dump(ledger, tmp, ensure_ascii=False, indent=2)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, folder / "tasks.json")
    print(args.action, args.task, args.owner, args.note)


def service(unit):
    if not re.fullmatch(r"asyncstm-[a-zA-Z0-9_.-]+\.service", unit):
        raise ValueError(f"非法服务名 {unit}")
    try:
        state = command("systemctl", "--user", "show", unit, "-p", "LoadState,ActiveState,MainPID")
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return "服务状态未知，请核对进程和锁"
    return " ".join(state.splitlines())


def run_status(root, run):
    # Counts refer to physical files only. Never read outcomes or sealed packets.
    folder = root / scope_path(run["dir"])
    print(f"  {run['id']}  {run['unit']}  {service(run['unit'])}")
    if "expected" in run and folder.is_dir():
        expected = int(run["expected"])
        nums = {int(p.stem) for p in folder.glob("[0-9][0-9][0-9][0-9].json") if p.is_file()}
        prefix = 0
        while prefix in nums:
            prefix += 1
        last = folder / f"{prefix-1:04}.json"
        stamp = (
            datetime.fromtimestamp(last.stat().st_mtime).astimezone().isoformat() if prefix else "—"
        )
        print(f"  文件 {len(nums)}/{expected}  连续前缀 {prefix}  最近落盘 {stamp}")
        if len(nums) != prefix or prefix > expected:
            print("  注意编号缺口或越界，先核对清单")
    elif not folder.is_dir():
        print("  本地无输出目录，不能据此判定服务未运行")
    for key, label in (("marker", "结束标记"), ("audit", "审计文件")):
        if key in run:
            path = root / scope_path(run[key])
            print(f"  {label} {'存在' if path.is_file() else '未见'}  {run[key]}")
    print(f"  输出 {folder}  日志 {root / scope_path(run['log'])}")


def show(primary, folder):
    print(now(), "当前", git_state(ROOT))
    if primary != ROOT:
        print("主工作树", git_state(primary))
    status = primary / "STATUS.md"
    if not status.exists():
        status = ROOT / "STATUS.md"
    if status.exists():
        print(status.read_text(encoding="utf8").strip())
    ledger = read_ledger(folder)
    for key, label in (("active", "本仓库认领中"), ("recent", "最近交接")):
        records = ledger[key].values() if key == "active" else reversed(ledger[key])
        print(f"\n{label}（{len(ledger[key])}）")
        for r in records:
            print(f"  {r['time']} {r['task']} {r['owner']} [{', '.join(r['scope'])}] {r['note']}")
            if key == "active":
                print("    登记时", r["checkout"])
    registry = primary / "docs/active_runs.json"
    print("\n服务器运行登记", registry)
    if registry.exists():
        for run in json.loads(registry.read_text(encoding="utf8")):
            run_status(primary, run)
    else:
        print("未找到服务器登记。请回到实验主机核对，勿据此重启任务。")
    print("认领只跨同一 Git 仓库的 worktree 生效。检查实际进程和锁后再启动实验。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action")
    commands.add_parser("show", help="只读查看全局进度、认领和实验现场（默认）")
    for name in ("claim", "update", "release"):
        cmd = commands.add_parser(name)
        cmd.add_argument("task")
        cmd.add_argument("--owner", required=True)
        cmd.add_argument("--note", required=True)
        if name == "claim":
            cmd.add_argument("--scope", nargs="+", required=True, help="计划写入的文件或目录")
    args = parser.parse_args()
    try:
        primary, folder = locations()
        if args.action in (None, "show"):
            show(primary, folder)
        else:
            edit(folder, args)
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        ImportError,
        subprocess.TimeoutExpired,
    ) as exc:
        parser.exit(1, f"交接检查失败，保留现有状态。{exc}\n")


if __name__ == "__main__":
    main()
