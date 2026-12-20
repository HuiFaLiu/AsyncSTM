"""Smoke-test the actual CLI across independent, disposable Git worktrees."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def tool(root, *args, check=True):
    return subprocess.run(
        [sys.executable, "scripts/handoff.py", *args],
        cwd=root,
        text=True,
        capture_output=True,
        check=check,
    )


@pytest.fixture
def trees(tmp_path):
    main, other = tmp_path / "main", tmp_path / "other"
    main.mkdir()
    git(main, "init", "-q")
    (main / "scripts").mkdir()
    shutil.copyfile(Path(__file__).parents[1] / "scripts/handoff.py", main / "scripts/handoff.py")
    git(main, "add", "--", "scripts/handoff.py")
    git(
        main,
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "initial",
    )
    git(main, "worktree", "add", "--detach", str(other))
    return main, other


def test_server_and_clone_views(trees):
    main, other = trees
    assert "未找到服务器登记" in tool(main).stdout
    assert not (main / ".git/asyncstm").exists()
    (main / "STATUS.md").write_text("主工作树任务")
    (main / "docs").mkdir()
    (main / "docs/active_runs.json").write_text(
        json.dumps(
            [
                dict(
                    id="T1",
                    unit="asyncstm-test.service",
                    dir="run",
                    expected=3,
                    marker="run/done.json",
                    audit="run/audit.json",
                    log="test.log",
                )
            ]
        )
    )
    (main / "run").mkdir()
    for name in ["0000.json", "0002.json", "0001.tmp", "done.json"]:
        (main / "run" / name).touch()
    output = tool(other).stdout
    assert "主工作树任务" in output
    assert "文件 2/3" in output and "连续前缀 1" in output and "编号缺口" in output
    assert "结束标记 存在" in output and "审计文件 未见" in output


def test_shared_claim_update_release(trees):
    main, other = trees
    owner = ["--owner", "one", "--note", "testing"]
    peer = ["--owner", "two", "--note", "peer"]
    tool(main, "claim", "TASK-1", *owner, "--scope", "src/sim", "tests/test_sim.py")
    assert "TASK-1 one" in tool(other).stdout
    for task, scope in [
        ("TASK-1", "README.md"),
        ("TASK-2", "src/sim/test.py"),
        ("TASK-2", "tests"),
        ("TASK-2", "../escape"),
    ]:
        assert tool(other, "claim", task, *peer, "--scope", scope, check=False).returncode
    tool(other, "claim", "TASK-3", *peer, "--scope", "src/similar")
    for action in ["update", "release"]:
        assert tool(other, action, "TASK-1", *peer, check=False).returncode
    tool(main, "update", "TASK-1", "--owner", "one", "--note", "updated")
    assert "updated" in tool(other).stdout
    tool(main, "release", "TASK-1", *owner)
    tool(other, "claim", "TASK-1", *peer, "--scope", "src/sim")
    output = tool(main).stdout
    assert "TASK-1 two" in output and "最近交接（1）" in output


def test_concurrent_claim_has_one_winner(trees):
    jobs = [
        subprocess.Popen(
            [
                sys.executable,
                "scripts/handoff.py",
                "claim",
                f"TASK-{i}",
                "--owner",
                str(i),
                "--note",
                "race",
                "--scope",
                "src/shared",
            ],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i, root in enumerate(trees)
    ]
    results = [job.communicate(timeout=15) for job in jobs]
    assert sorted(job.returncode for job in jobs) == [0, 1], results
    assert "冲突" in "".join(err for _, err in results)
    assert "认领中（1）" in tool(trees[0]).stdout
