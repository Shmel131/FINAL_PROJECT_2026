"""Supervisor for a single GPU. Uses spawn, independent optimizers and bounded disk retention."""

import argparse
import csv
import fcntl
import hashlib
import multiprocessing as mp
import shutil
import signal
import subprocess
import sys
import time
import traceback

from .confirm import compare, confirm_plan, controls
from .plan import (
    OUT,
    ROOT,
    TEACHERS,
    WORK,
    announce,
    pack,
    plan,
    read,
    save,
    update,
)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(cpu):
    if shutil.disk_usage(WORK).free < 14 * 2**30:
        raise RuntimeError("Нужно хотя бы 14 GiB свободного места для продолжения")
    sources = {}
    for file in ["core.py", "train.py"]:
        sources[file] = sha(ROOT / file)
    for model, files in read(ROOT / "weights.json").items():
        for name, value in files.items():
            if sha(WORK / "models" / model / name) != value:
                raise RuntimeError(f"Проверь файл {model}/{name}")
    for split in ("train", "dev"):
        for name in (".complete", f"rus-{split}-rel.tsv", f"rus-{split}-ent.tsv"):
            sources[name + split] = sha(WORK / "data" / split / name)
    sources["schema"] = sha(WORK / "data" / "annotation.conf")
    for job in TEACHERS:
        folder = WORK / "runs" / job
        summary = read(folder / "summary.json")
        sig = summary["signature"]
        if (
            sig["config"]["name"] != "joint"
            or str(sig["config"]["seed"]) != job.split("_")[1]
            or (sig["smoke"] and not cpu)
        ):
            raise RuntimeError(f"Неверный учитель {job}")
        sources[job] = sha(folder / "best.pt")
        if summary["sha256"] != sources[job]:
            raise RuntimeError(f"Не совпадает SHA256 для {job}")
    return sources


def gpu():
    args = [
        "nvidia-smi",
        "-i",
        "0",
        "--query-gpu=temperature.gpu,power.draw,power.limit,utilization.gpu,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    values = subprocess.check_output(args, text=True, timeout=12).strip().split(",")
    return [float(v) if v.strip() not in ("[N/A]", "N/A") else None for v in values]


def check_gpu(values, starting=False):
    temp, _, limit, _, _, free = values
    if limit is None or limit > 200.1:
        raise RuntimeError(
            "Проверь лимит GPU 0. Для этой серии установи sudo nvidia-smi -i 0 -pl 200"
        )
    if temp is None or temp >= 78:
        raise RuntimeError(f"Пауза по температуре GPU 0 ({temp} °C). Проверь охлаждение.")
    if starting and (free is None or free < 12288):
        raise RuntimeError("Нужно 12 GiB свободной VRAM на GPU 0. Проверь ollama ps и nvidia-smi.")


def entry(*args):
    from .worker import worker

    worker(*args)


def choose(solo, dual):
    return 2 if dual >= 1.05 * solo else 1


class Supervisor:
    def __init__(self, args, root):
        self.args, self.root = args, root
        self.started = time.monotonic()
        self.end = self.started + args.hours * 3600
        self.deadline = self.end - (0 if args.smoke else min(90, args.hours * 3600 * 0.05))
        self.last_check = 0
        self.processes = {}
        self.pipes = {}
        self.active = {}
        self.items = {}
        self.jobs = confirm_plan() if args.confirm else plan()
        if args.smoke and args.confirm:
            self.jobs = dict(list(self.jobs.items())[:2])
        elif args.smoke:
            self.jobs = {k: self.jobs[k] for k in ["kd42_s42", "mix_d0_s42"]}
        self.slots = 0

    def status(self, state, **extra):
        save(
            self.root / "status.json",
            dict(
                state=state,
                completed=len(self.items),
                planned=len(self.jobs),
                active=self.active,
                workers=self.slots,
                elapsed_minutes=round((time.monotonic() - self.started) / 60, 2),
                budget_hours=self.args.hours,
                updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **extra,
            ),
        )
        if state != "training" or extra:
            announce(f"{state} | завершено {len(self.items)}/{len(self.jobs)} | {extra}")

    def guard(self):
        if time.monotonic() - self.last_check < 10:
            return
        free = shutil.disk_usage(WORK).free / 2**30
        if free < 12.5:
            raise OSError("Мало места. Сохрани предыдущие результаты и освободи место.")
        if not self.args.cpu:
            row = gpu()
            filename = self.root / "gpu.csv"
            first = not filename.exists()
            with filename.open("a", newline="") as stream:
                writer = csv.writer(stream)
                if first:
                    writer.writerow(
                        [
                            "utc",
                            "temp_c",
                            "watts",
                            "limit_w",
                            "gpu_pct",
                            "used_mib",
                            "free_mib",
                            "free_disk_gib",
                        ]
                    )
                writer.writerow([time.strftime("%FT%TZ", time.gmtime()), *row, round(free, 2)])
            check_gpu(row)
        self.last_check = time.monotonic()

    def receive(self, rank):
        pipe = self.pipes[rank]
        while not pipe.poll(1):
            self.guard()
            if not self.processes[rank].is_alive():
                raise RuntimeError(f"Worker {rank} stopped")
        kind, payload = pipe.recv()
        if kind == "error":
            raise RuntimeError(payload)
        return payload

    def open(self, rank):
        ctx = mp.get_context("spawn")
        local, remote = ctx.Pipe()
        proc = ctx.Process(
            target=entry,
            args=(
                remote,
                rank,
                self.root,
                self.args.smoke,
                self.args.cpu,
                self.sources,
            ),
        )
        proc.start()
        remote.close()
        self.processes[rank] = proc
        self.pipes[rank] = local
        self.receive(rank)

    def close(self, rank, force=False):
        if rank not in self.processes:
            return
        p = self.processes.pop(rank)
        pipe = self.pipes.pop(rank)
        if p.is_alive() and not force:
            try:
                pipe.send(("exit",))
            except (BrokenPipeError, OSError):
                pass
            p.join(8)
        if p.is_alive():
            p.terminate()
            p.join(5)
        if p.is_alive():
            p.kill()
        p.join()
        pipe.close()

    def pilot(self):
        cfg = plan()["mix_s42"]

        def trial(n, count, epoch):
            start = time.monotonic()
            for rank in range(n):
                self.pipes[rank].send(("pilot", cfg, count, epoch))
            result = [self.receive(r) for r in range(n)]
            wall = time.monotonic() - start
            return dict(
                workers=n,
                wall_s=wall,
                docs_per_s=sum(r["docs"] for r in result) / wall,
                skipped=sum(r["skipped"] for r in result),
            )

        trial(1, 4 if self.args.smoke else 32, 1)
        if self.args.workers == "1":
            self.slots = 1
            save(self.root / "pilot.json", dict(selected=1, manual=True))
            return
        self.open(1)
        trial(2, 4 if self.args.smoke else 32, 1)
        n = 4 if self.args.smoke else 160
        runs = [trial(1, n, 2), trial(2, n, 2), trial(2, n, 3), trial(1, n, 3)]

        def rate(slots):
            return sum(r["docs_per_s"] for r in runs if r["workers"] == slots) / 2

        a, b = rate(1), rate(2)
        self.slots = 2 if self.args.workers == "2" else choose(a, b)
        result = dict(
            solo_docs_s=a,
            dual_docs_s=b,
            ratio=b / a,
            selected=self.slots,
            trials=runs,
            manual=self.args.workers != "auto",
        )
        save(self.root / "pilot.json", result)
        announce(
            f"Пилот: один {a:.2f} док/с, два вместе {b:.2f} док/с, x{b / a:.2f}. Выбрано {self.slots}"
        )
        if self.slots == 1:
            self.close(1)

    def run(self):
        args = self.args
        root = self.root
        self.status("preflight")
        if not args.cpu:
            check_gpu(gpu(), starting=True)
        self.sources = verify(args.cpu)
        config = dict(
            version=1,
            smoke=args.smoke,
            cpu=args.cpu,
            sources=self.sources,
            jobs=self.jobs,
        )
        if args.confirm and not args.smoke:
            config["controls"] = controls(self.sources)
            if not (root / "plan.json").exists() and shutil.disk_usage(WORK).free < 17 * 2**30:
                raise RuntimeError(
                    "Перед первой проверкой нужны 17 GiB свободного места с учётом резерва"
                )
        if (root / "plan.json").exists() and read(root / "plan.json") != config:
            raise ValueError(
                "Изменились входные данные или план. Сохрани существующую папку отдельно."
            )
        save(root / "plan.json", config)
        self.items = update(root)
        queue = [k for k in self.jobs if k not in self.items]
        self.guard()
        self.status("loading")
        self.open(0)
        if queue and not (root / "STOP").exists() and time.monotonic() < self.deadline:
            self.status("pilot")
            self.pilot()
        pack(root)
        last = time.monotonic()
        while True:
            self.guard()
            stop = (root / "STOP").exists() or time.monotonic() >= self.deadline
            for rank in range(self.slots):
                if rank in self.active:
                    if not self.pipes[rank].poll():
                        if not self.processes[rank].is_alive():
                            raise RuntimeError(f"Worker {rank} stopped")
                        continue
                    result = self.receive(rank)
                    name = self.active.pop(rank)
                    announce(f"{name} | {result}")
                    self.items = update(root)
                    self.status("training")
                    pack(root)
                if not stop and queue:
                    name = queue.pop(0)
                    self.active[rank] = name
                    announce(
                        f"worker {rank} | {name} | завершено {len(self.items)}/{len(self.jobs)}"
                    )
                    self.pipes[rank].send(("run", self.jobs[name], self.deadline))
                    self.status("training")
            if not self.active:
                break
            if time.monotonic() - last > 60:
                self.status("training")
                pack(root)
                last = time.monotonic()
            time.sleep(0.4)
        self.close(1)
        stopped = (root / "STOP").exists()
        if not stopped:
            self.status("solo_benchmark")
            benches = {}
            for depth in [3, 0, 1, 2]:
                if (root / "STOP").exists() or time.monotonic() >= self.end:
                    break
                candidates = [
                    n
                    for n, s in self.items.items()
                    if s["config"]["depth"] == depth and (root / "jobs" / n / "best.pt").is_file()
                ]
                if candidates:
                    name = max(candidates, key=lambda n: self.items[n]["best"]["f1"])
                    self.pipes[0].send(("bench", self.jobs[name]))
                    benches[name] = self.receive(0)
                    save(root / "solo_latency.json", benches)
        final = (
            "complete"
            if len(self.items) == len(self.jobs)
            else ("paused" if stopped else "budget_reached")
        )
        if final == "complete" and args.confirm and not args.smoke:
            results = compare(root, self.items, config["controls"])
            for row in results:
                announce(
                    f"{row['model']} vs {row['reference']} | {row['delta_pp']:+.3f} п. п. | {row['wins']}/{row['n']}"
                )
        self.status(final)


def main():
    import math

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "pack", "plan"])
    parser.add_argument("--hours", type=float, default=12)
    parser.add_argument("--workers", choices=["auto", "1", "2"], default="auto")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if not 0 < args.hours <= 168 or not math.isfinite(args.hours):
        parser.error("hours must be positive and <=168")
    if args.cpu and not args.smoke:
        parser.error("CPU mode requires --smoke")
    if args.action == "plan":
        for i, k in enumerate(confirm_plan() if args.confirm else plan(), 1):
            print(i, k)
        return
    root = WORK / "confirm" if args.confirm else OUT
    if args.smoke:
        root = root.with_name(root.name + "_smoke")
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "pack":
        pack(root)
        print(root / "results.zip")
        return
    lock = (WORK / "queue.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("Другая очередь уже работает")
    (root / "STOP").unlink(missing_ok=True)
    sup = Supervisor(args, root)

    def request_pause(*_):
        (root / "STOP").touch()

    signal.signal(signal.SIGINT, request_pause)
    try:
        sup.run()
    except BaseException as exc:
        (root / "STOP").touch()
        for rank in list(sup.processes):
            sup.close(rank, True)
        sup.status("error", message=str(exc)[-2000:])
        traceback.print_exc()
        sys.exit(1)
    finally:
        for rank in list(sup.processes):
            sup.close(rank)
        pack(root)


if __name__ == "__main__":
    main()
