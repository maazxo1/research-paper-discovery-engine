"""Rehearse the weekly merge (.github/workflows/weekly.yml) on this PC, without deploying.

Runs the workflow's own commands on the full index and measures each step, because GitHub's
runner has fixed limits: 16 GB of memory, 14 GB of disk, 6 hours, 4 cores (doc 09, ADR-042).

  uv run --project pipeline --no-sync --with psutil python tools/rehearse-weekly.py
      [--from STEP] [--to STEP]

- Starts from only the files a data release would hold, hard-linked into out/rehearsal/live.
- Reads the new papers from the live D1; never writes to it. Purge and intake are not run.
- Every step is held to four cores.
- The site is assembled in a copy of the Worker folder, so the deploy ledger stays untouched.
- Stops a step when Windows is about to run out of memory.

Results: out/rehearsal/report.json, one entry per step (kept when resuming with --from).
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "out/full"
WORK = REPO / "out/rehearsal"
LIVE, NEXT, SITE = WORK / "live", WORK / "next", WORK / "site"
WORKER = WORK / "worker"
REPORT = WORK / "report.json"
CORES = 4
MIN_FREE = 1.5 * 2**30  # bytes that must stay allocatable
#: What the workflow stores after a deploy, and all the next run gets.
STATE = (
    "corpus.parquet",
    "vectors.f16.npy",
    "vectors.f16.meta.json",
    "similar.npz",
    "meta.json",
    "quality-reference.json",
    "ltr/model",
    "eval/query-vectors.f32.npy",
    "eval/query-vectors.f32.meta.json",
)


def tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise SystemExit(f"{name} is not on PATH")
    return path


class MemoryStatus(ctypes.Structure):
    _fields_ = (
        ("length", ctypes.c_ulong),
        ("load", ctypes.c_ulong),
        *((name, ctypes.c_ulonglong) for name in ("total_phys", "avail_phys", "total_commit")),
        *((name, ctypes.c_ulonglong) for name in ("avail_commit", "total_v", "avail_v", "ext")),
    )


def allocatable() -> int:
    """Bytes Windows can still promise to programs (RAM and page file together)."""
    status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return int(status.avail_commit)


def size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def link_tree(names: tuple[str, ...], src: Path, dst: Path) -> None:
    for name in names:
        source = src / name
        files = [f for f in source.rglob("*") if f.is_file()] if source.is_dir() else [source]
        for f in files:
            to = dst / f.relative_to(src)
            to.parent.mkdir(parents=True, exist_ok=True)
            to.unlink(missing_ok=True)
            os.link(f, to)


class Meter:
    """Peak memory of a process and everything it starts, sampled four times a second."""

    def __init__(self, pid: int, trace: Path) -> None:
        self.root = psutil.Process(pid)
        self.trace = trace
        self.private = self.resident = 0
        self.stopped_for_memory = False
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _tree(self) -> list[psutil.Process]:
        try:
            return [self.root, *self.root.children(recursive=True)]
        except psutil.NoSuchProcess:
            return []

    def _run(self) -> None:
        while not self._done.wait(0.25):
            private = resident = 0
            tree = self._tree()
            for p in tree:
                try:
                    m = p.memory_info()
                except psutil.Error:
                    continue
                private += getattr(m, "private", m.rss)
                resident += m.rss
            if private > self.private * 1.02:  # when each new peak was reached
                at = f"{time.strftime('%H:%M:%S')} {private / 2**30:.2f} GB"
                with self.trace.open("a", encoding="utf-8") as f:
                    f.write(at + "\n")
            self.private = max(self.private, private)
            self.resident = max(self.resident, resident)
            if allocatable() < MIN_FREE:
                self.stopped_for_memory = True
                for p in reversed(tree):
                    with contextlib.suppress(psutil.Error):
                        p.kill()
                return

    def stop(self) -> None:
        self._done.set()
        self._thread.join()


def steps() -> list[tuple[str, list[list[str]], Path]]:
    uv = [tool("uv"), "run", "--project", "pipeline", "--no-sync", "rpde"]
    pnpm, node = tool("pnpm"), tool("node")
    live, nxt, site = str(LIVE), str(NEXT), str(SITE)
    version = json.loads((BASE / "site/idx/manifest.json").read_text("utf-8"))["index_version"] + 1
    return [
        ("merge", [[*uv, "weekly", "merge", "--base", live, "--out", nxt]], REPO),
        (
            "index",
            [[*uv, "retractions"], [*uv, "weekly", "index", "--base", live, "--out", nxt]],
            REPO,
        ),
        (
            "build",
            [
                [
                    *(pnpm, "--filter", "@rpde/index-builder", "build-index", "--in", nxt),
                    *("--out", site, "--index-version", str(version), "--snapshot", "rehearsal"),
                ]
            ],
            REPO,
        ),
        ("check", [[*uv, "weekly", "check", "--base", live, "--out", nxt, "--site", site]], REPO),
        ("assemble", [[node, "assemble-site.mjs", "--index", site, "--out", "deploy"]], WORKER),
    ]


def prepare(step: str) -> None:
    if step == "merge":
        for d in (LIVE, NEXT, SITE):
            shutil.rmtree(d, ignore_errors=True)
        link_tree(STATE, BASE, LIVE)
    elif step == "build":
        shutil.copytree(LIVE / "ltr/model", NEXT / "ltr/model", dirs_exist_ok=True)
    elif step == "assemble":
        shutil.rmtree(WORKER, ignore_errors=True)
        WORKER.mkdir(parents=True)
        app = REPO / "apps/worker"
        shutil.copy(app / "scripts/assemble-site.mjs", WORKER)
        shutil.copy(app / "deployed-index.json", WORKER)
        shutil.copytree(app / "public", WORKER / "public")


def run(name: str, commands: list[list[str]], cwd: Path) -> dict[str, object]:
    prepare(name)
    t0 = time.perf_counter()
    private = resident = 0
    ok = True
    for command in commands:
        with (WORK / f"{name}.log").open("ab") as log:
            p = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT
            )
            meter = Meter(p.pid, WORK / f"{name}.peaks.txt")
            code = p.wait()
            meter.stop()
        private, resident = max(private, meter.private), max(resident, meter.resident)
        if code != 0:
            why = "too little memory left" if meter.stopped_for_memory else f"exit {code}"
            print(f"{name}: failed ({why}), see {WORK / f'{name}.log'}", flush=True)
            ok = False
            break
    entry: dict[str, object] = {
        "ok": ok,
        "seconds": round(time.perf_counter() - t0, 1),
        "peak_private_bytes": private,
        "peak_resident_bytes": resident,
        "disk_bytes": {d.name: size(d) for d in (LIVE, NEXT, SITE, WORKER) if d.exists()},
    }
    print(name, json.dumps(entry), flush=True)
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    names = [s[0] for s in steps()]
    parser.add_argument("--from", dest="start", choices=names, default=names[0])
    parser.add_argument("--to", dest="end", choices=names, default=names[-1])
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # GitHub's machine has no GPU
    psutil.Process().cpu_affinity(list(range(CORES)))  # child processes inherit it
    report = json.loads(REPORT.read_text("utf-8")) if REPORT.exists() else {}
    for name, commands, cwd in steps()[names.index(args.start) : names.index(args.end) + 1]:
        report[name] = run(name, commands, cwd)
        REPORT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        if not report[name]["ok"]:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
