"""Exercise docking wall-time requeue handling with mocked commands."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("signal_child,restarts,requeue_result,child_result,expected_result,requeues", [
    (False, 0, 0, 0, 0, 0), (False, 0, 0, 7, 7, 0),
    (True, 0, 0, 7, 0, 1), (True, 3, 0, 7, 7, 0), (True, 0, 1, 7, 7, 1),
])
def test_shell_wait_and_requeue(tmp_path, signal_child, restarts, requeue_result,
                                child_result, expected_result, requeues):
    repo = tmp_path / "repo"
    env_script = repo / "scripts/configuration/env.sh"
    env_script.parent.mkdir(parents=True)
    env_script.write_text("conda() { :; }\n")
    binary = tmp_path / "bin"
    binary.mkdir()
    python = binary / "python"
    python.write_text(f"#!{sys.executable}\n" + '''
import os, signal, sys, time
if sys.argv[1] == "-":
    print(3)
    sys.exit(0)
if os.environ["MOCK_SIGNAL"] == "1":
    time.sleep(0.1)
    os.kill(int(os.environ["TARGET_SHELL"]), signal.SIGUSR1)
time.sleep(0.2)
sys.exit(int(os.environ["MOCK_CHILD_RESULT"]))
''')
    python.chmod(0o755)
    scontrol = binary / "scontrol"
    scontrol.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$MOCK_REQUEUES"\nexit "$MOCK_REQUEUE_RESULT"\n')
    scontrol.chmod(0o755)
    driver = tmp_path / "driver.sh"
    driver.write_text('''#!/bin/bash
set -Eeuo pipefail
export TARGET_SHELL=$$
REPO_ROOT="$1"
source "$2"
run_hdockking_stage 02_docking "$REPO_ROOT/pipeline.yaml"
''')
    calls = tmp_path / "requeues.txt"
    env = {**os.environ, "PATH": str(binary) + os.pathsep + os.environ["PATH"],
           "SLURM_JOB_ID": "mock_job", "SLURM_RESTART_COUNT": str(restarts),
           "MOCK_SIGNAL": str(int(signal_child)), "MOCK_CHILD_RESULT": str(child_result),
           "MOCK_REQUEUE_RESULT": str(requeue_result), "MOCK_REQUEUES": str(calls),
           "TARGET_SHELL": "", "HDOCKKING_ENV": "hdockking", "TMPDIR": str(tmp_path),
           "CONDA_DEFAULT_ENV": "hdockking", "CONDA_PREFIX": str(tmp_path / "env")}
    env.pop("SLURM_ARRAY_TASK_ID", None)
    launcher = REPO / "scripts/docking/hdockking/orchestration/slurm_common.sh"
    result = subprocess.run(["/bin/bash", str(driver), str(repo), str(launcher)], env=env,
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == expected_result, result.stdout + result.stderr
    observed = calls.read_text().splitlines() if calls.exists() else []
    assert observed == ["requeue mock_job"] * requeues
