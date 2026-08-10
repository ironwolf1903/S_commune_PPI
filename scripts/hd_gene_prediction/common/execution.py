"""Subprocess, CPU-allocation, and parallel work-unit execution helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Generic, Mapping, Sequence, TypeVar

InputType = TypeVar("InputType")
ResultType = TypeVar("ResultType")


class CommandExecutionError(RuntimeError):
    """Describe a failed external command and its captured output paths."""

    def __init__(
        self,
        command: Sequence[str],
        return_code: int,
        stdout_path: Path,
        stderr_path: Path,
    ) -> None:
        """Initialize a command failure.

        Args:
            command: Exact executed command.
            return_code: Process exit status.
            stdout_path: Captured standard-output path.
            stderr_path: Captured standard-error path.
        """
        import shlex

        super().__init__(
            f"Command exited with status {return_code}: {shlex.join(command)}; "
            f"stderr={stderr_path}"
        )
        self.command = list(command)
        self.return_code = return_code
        self.stdout_path = stdout_path
        self.stderr_path = stderr_path


@dataclass(frozen=True)
class CpuAllocation:
    """Resolved CPU budget for parallel work-unit scheduling."""

    total_cpus: int
    threads_per_miniprot: int
    maximum_parallel_work_units: int
    cpu_source: str


@dataclass(frozen=True)
class CollectedFailure(Generic[InputType]):
    """Pair a failed input with the exception raised by its worker."""

    item: InputType
    exception: Exception


def discover_executable(executable: str) -> Path:
    """Locate an executable on ``PATH`` or validate an explicit path.

    Args:
        executable: Command name or filesystem path.

    Returns:
        Resolved executable path.

    Raises:
        FileNotFoundError: If the executable cannot be found.
    """
    candidate = Path(executable).expanduser()
    if candidate.parent != Path("."):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
        raise FileNotFoundError(f"Executable is missing or not executable: {candidate}")
    found = shutil.which(executable)
    if found is None:
        raise FileNotFoundError(f"Executable not found on PATH: {executable}")
    return Path(found).resolve()


def executable_version(executable: Path) -> str:
    """Retrieve the first nonempty line of an executable's version output.

    Args:
        executable: Resolved executable path.

    Returns:
        Version line, or a descriptive unavailable value.
    """
    for flag in ("--version", "-V"):
        try:
            result = subprocess.run(
                [str(executable), flag],
                capture_output=True,
                check=False,
                text=True,
                encoding="utf-8",
                timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        text = (result.stdout or result.stderr).strip()
        if text:
            return text.splitlines()[0]
    return "version unavailable"


def run_subprocess(
    command: Sequence[str],
    stdout_path: Path,
    stderr_path: Path,
    cwd: Path | None = None,
) -> None:
    """Execute a command while capturing UTF-8 stdout and stderr.

    Args:
        command: Exact argument vector without shell interpretation.
        stdout_path: Destination for standard output.
        stderr_path: Destination for standard error.
        cwd: Optional command working directory.

    Raises:
        CommandExecutionError: If the process exits nonzero.
        OSError: If output files or the process cannot be opened.
    """
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("w", encoding="utf-8") as stdout_handle, \
            stderr_path.open("w", encoding="utf-8") as stderr_handle:
        result = subprocess.run(
            list(command),
            cwd=cwd,
            stdout=stdout_handle,
            stderr=stderr_handle,
            check=False,
        )
    if result.returncode != 0:
        raise CommandExecutionError(
            command, result.returncode, stdout_path, stderr_path
        )


def slurm_environment(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return relevant Slurm variables present in the environment.

    Args:
        environ: Optional environment mapping for testing.

    Returns:
        Deterministically ordered Slurm key-value mapping.
    """
    source = os.environ if environ is None else environ
    return {
        key: source[key]
        for key in sorted(source)
        if key.startswith("SLURM_")
    }


def resolve_cpu_allocation(
    configured_total_cpus: int | None,
    threads_per_miniprot: int,
    configured_maximum_parallel: int | None,
    work_unit_count: int,
    environ: Mapping[str, str] | None = None,
    cpu_count: Callable[[], int | None] = os.cpu_count,
) -> CpuAllocation:
    """Resolve CPUs and worker count without oversubscribing miniprot threads.

    Args:
        configured_total_cpus: Explicit YAML CPU budget, if present.
        threads_per_miniprot: Threads requested by each miniprot process.
        configured_maximum_parallel: Optional upper worker bound.
        work_unit_count: Number of scheduled records.
        environ: Optional environment mapping for tests.
        cpu_count: CPU detection callback for tests.

    Returns:
        Validated CPU allocation.

    Raises:
        ValueError: If counts are invalid or one process exceeds the budget.
    """
    environment = os.environ if environ is None else environ
    slurm_cpus = environment.get("SLURM_CPUS_PER_TASK")
    if configured_total_cpus is not None:
        total_cpus = int(configured_total_cpus)
        source = "config"
    elif slurm_cpus is not None:
        total_cpus = int(slurm_cpus)
        source = "SLURM_CPUS_PER_TASK"
    else:
        detected = cpu_count()
        total_cpus = int(detected) if detected is not None else 1
        source = "os.cpu_count" if detected is not None else "fallback"
    threads = int(threads_per_miniprot)
    if total_cpus < 1 or threads < 1:
        raise ValueError("CPU and miniprot thread counts must be at least one")
    cpu_workers = total_cpus // threads
    if cpu_workers < 1:
        raise ValueError(
            "A miniprot work unit requests more CPUs than available: "
            f"total_cpus={total_cpus}, threads_per_miniprot={threads}"
        )
    workers = min(work_unit_count, cpu_workers) if work_unit_count else 0
    if configured_maximum_parallel is not None:
        maximum = int(configured_maximum_parallel)
        if maximum < 1:
            raise ValueError("maximum_parallel_work_units must be null or >= 1")
        workers = min(workers, maximum)
    return CpuAllocation(total_cpus, threads, workers, source)


def execute_parallel(
    items: Sequence[InputType],
    worker: Callable[[InputType], ResultType],
    maximum_workers: int,
    fail_fast: bool = False,
) -> tuple[list[tuple[InputType, ResultType]], list[CollectedFailure[InputType]]]:
    """Execute deterministically submitted work through a shared worker queue.

    Args:
        items: Inputs already sorted into deterministic submission order.
        worker: Complete independent work-unit callable.
        maximum_workers: Concurrent worker count.
        fail_fast: Cancel pending work after the first failure when true.

    Returns:
        Successful input-result pairs and collected failures. Both collections
        are returned in original input order, independent of completion order.

    Raises:
        ValueError: If work exists but ``maximum_workers`` is less than one.
    """
    if not items:
        return [], []
    if maximum_workers < 1:
        raise ValueError("maximum_workers must be at least one")
    positions = {id(item): position for position, item in enumerate(items)}
    successes: list[tuple[InputType, ResultType]] = []
    failures: list[CollectedFailure[InputType]] = []
    if maximum_workers == 1:
        for item in items:
            try:
                successes.append((item, worker(item)))
            except Exception as exc:
                failures.append(CollectedFailure(item, exc))
                if fail_fast:
                    break
    else:
        with ThreadPoolExecutor(max_workers=maximum_workers) as executor:
            futures: dict[Future[ResultType], InputType] = {
                executor.submit(worker, item): item for item in items
            }
            for future in as_completed(futures):
                item = futures[future]
                try:
                    successes.append((item, future.result()))
                except Exception as exc:
                    failures.append(CollectedFailure(item, exc))
                    if fail_fast:
                        for pending in futures:
                            pending.cancel()
                        break
    successes.sort(key=lambda pair: positions[id(pair[0])])
    failures.sort(key=lambda failure: positions[id(failure.item)])
    return successes, failures
