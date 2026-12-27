"""One supervised, restartable five-fold experiment on GPU 0."""

import argparse
import csv
import fcntl
import platform
import shutil
import signal
import subprocess
import sys
import time

from night.main import check_gpu, gpu
from night.plan import ROOT, WORK, announce, read, save

from .design import FOLDS, build, jobs
from .report import aggregate, completed, pack


def chunks(names, workers):
    return [names[i::workers] for i in range(min(workers, len(names)))]


def space(root):
    return shutil.disk_usage(root).free / 2**30


def preflight(cpu, root):
    if not cpu:
        check_gpu(gpu(), starting=True)
        if not (root / "plan.json").exists() and space(WORK) < 18:
            raise RuntimeError("Нужно 18 ГиБ свободного места с учётом запаса, проверь df -h .")
    if space(WORK) < 13:
        raise RuntimeError("Осталось меньше 13 ГиБ, проверь df -h .")


class Queue:
    def __init__(self, root, args, lock):
        self.root, self.args, self.lock = root, args, lock
        self.started = time.monotonic()
        self.deadline = self.started + args.hours * 3600
        self.last_pack = self.started
        self.stop_path = root / "STOP"
        self.spec = None
        self.stage = {}
        self.processes = []

    def update(self, state, **extra):
        done = (
            sum(
                (self.root / "jobs" / j["name"] / "finished.json").is_file()
                for j in self.spec["jobs"]
            )
            if self.spec
            else 0
        )
        planned = len(self.spec["jobs"]) if self.spec else 0
        row = dict(
            state=state,
            completed=done,
            total=planned,
            elapsed_minutes=round((time.monotonic() - self.started) / 60, 2),
            hours=self.args.hours,
            utc=time.strftime("%FT%TZ", time.gmtime()),
            **self.stage,
            **extra,
        )
        save(self.root / "status.json", row)
        if state != "running":
            announce(f"{state} | {done}/{planned} | {self.stage} | {extra}")

    def stopped(self):
        return self.stop_path.exists() or time.monotonic() >= self.deadline

    def guard(self):
        free = space(self.root)
        if free < 12.25:
            raise OSError("Свободно меньше 12,25 ГиБ")
        if self.args.cpu:
            return
        row = gpu()
        f = self.root / "gpu.csv"
        first = not f.exists()
        with f.open("a", newline="") as log:
            w = csv.writer(log)
            if first:
                w.writerow(
                    [
                        "utc",
                        "temp_c",
                        "watts",
                        "limit_w",
                        "gpu_pct",
                        "used_mib",
                        "free_mib",
                        "disk_free_gib",
                        "fold",
                        "phase",
                    ]
                )
            w.writerow(
                [
                    time.strftime("%FT%TZ", time.gmtime()),
                    *row,
                    round(free, 2),
                    self.stage["fold"],
                    self.stage["phase"],
                ]
            )
        check_gpu(row)

    def terminate(self):
        for proc in self.processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in self.processes:
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self.processes = []

    def stage_run(self, fold, phase, queue):
        workers = 1 if phase == "solo" else self.args.workers
        assignments = chunks(queue, workers)
        self.stage = dict(fold=fold, phase=phase, workers=len(assignments))
        self.update("starting")
        self.guard()
        for rank, names in enumerate(assignments):
            save(
                self.root / f"worker_{rank}.json",
                dict(fold=fold, names=names, deadline=self.deadline),
            )
            command = [sys.executable, "-u", "-m", "crossval.engine", str(self.root), str(rank)]
            self.processes.append(
                subprocess.Popen(command, cwd=ROOT, pass_fds=(self.lock.fileno(),))
            )
        check = time.monotonic()
        last_count = -1
        while any(p.poll() is None for p in self.processes):
            if any(p.poll() not in (None, 0) for p in self.processes):
                raise RuntimeError("Worker stopped, see queue.log")
            if time.monotonic() >= check:
                self.guard()
                self.update("pausing" if self.stopped() else "running")
                count = read(self.root / "status.json")["completed"]
                if time.monotonic() - self.last_pack >= 600 and last_count != count:
                    pack(self.root, self.spec)
                    self.last_pack = time.monotonic()
                    last_count = count
                check = time.monotonic() + 10
            time.sleep(1)
        if any(p.wait() != 0 for p in self.processes):
            raise RuntimeError("Worker stopped, see queue.log")
        self.processes = []
        if not self.stopped() and any(
            not (self.root / "jobs" / n / "finished.json").exists() for n in queue
        ):
            raise RuntimeError("Incomplete stage")

    def run(self):
        self.stop_path.unlink(missing_ok=True)
        self.update("preflight")
        preflight(self.args.cpu, self.root)
        spec = build(self.args.smoke, self.args.cpu)
        frozen = self.root / "plan.json"
        if frozen.exists() and read(frozen) != spec:
            raise ValueError("План, данные или код изменились. Прежний прогон сохранён.")
        self.spec = spec
        if not frozen.exists():
            save(frozen, spec)
        import torch

        if not self.args.cpu and (
            not torch.cuda.is_available() or "sm_70" not in torch.cuda.get_arch_list()
        ):
            raise RuntimeError("Проверь PyTorch и sm_70")
        save(
            self.root / "environment.json",
            dict(
                device="CPU smoke" if self.args.cpu else torch.cuda.get_device_name(0),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                python=platform.python_version(),
            ),
        )
        done = completed(self.root, spec, verify=True)
        # Only files created by this exact plan. Atomic .part files are never valid checkpoints.
        for job in spec["jobs"]:
            d = self.root / "jobs" / job["name"]
            for part in ("best.pt.part", "resume.pt.part"):
                (d / part).unlink(missing_ok=True)
            if job["name"] in done:
                (d / "resume.pt").unlink(missing_ok=True)
                if not job["retain"]:
                    (d / "best.pt").unlink(missing_ok=True)
        for f in spec["folds"]:
            fold = f["fold"]
            for phase in ("solo", "dual"):
                names = [
                    j["name"]
                    for j in spec["jobs"]
                    if j["fold"] == fold and j["phase"] == phase and j["name"] not in done
                ]
                if names:
                    if self.stopped():
                        break
                    self.stage_run(fold, phase, names)
                    done = completed(self.root, spec)
                    self.update("stage_end")
                    pack(self.root, spec)
            if self.stopped():
                break
        if len(done) == len(spec["jobs"]):
            self.stage = {}
            self.update("aggregating")
            aggregate(self.root, spec)
            self.update("complete")
        else:
            self.update("paused" if self.stop_path.exists() else "budget_reached")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["run", "plan", "pack", "check"])
    p.add_argument("--hours", type=float, default=48)
    p.add_argument("--workers", type=int, choices=[1, 2], default=2)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    if a.cpu and not a.smoke or not 0 < a.hours <= 168:
        p.error("CPU requires smoke, hours must be in (0, 168]")
    root = WORK / ("cv_smoke_cpu" if a.cpu else "cv_smoke" if a.smoke else "cv")
    if a.action == "plan":
        for n in range(1, FOLDS + 1):
            rows = jobs(n)
            print(n, len(rows), [j["family"] for j in rows if j["seed"] == 42])
        return
    if a.action == "check":
        preflight(a.cpu, root)
        return
    root.mkdir(parents=True, exist_ok=True)
    with (WORK / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Другая очередь уже работает") from None
        if a.action == "pack":
            print(pack(root, read(root / "plan.json")))
            return
        q = Queue(root, a, lock)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: q.stop_path.touch())
        try:
            q.run()
        except BaseException as exc:
            q.terminate()
            q.update("error", message=str(exc)[-1000:])
            raise
        finally:
            q.terminate()
            if q.spec:
                announce(f"Архив: {pack(root, q.spec)}")


if __name__ == "__main__":
    main()
