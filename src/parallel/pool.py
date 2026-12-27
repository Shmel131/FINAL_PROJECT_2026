"""Cooperative scheduler. A single supervisor is the owner of the queue and output ZIP."""

import csv
import multiprocessing as mp
import os
import time
from multiprocessing.connection import wait

from bridge.main import tick, utc
from night.plan import announce, save

from .design import choose_speed
from .worker import worker


class GPUFull(RuntimeError):
    pass


class Pool:
    def __init__(self, root, spec, n):
        self.root, self.spec = root, spec
        self.n = n
        self.pipes = []
        self.procs = []
        self.next_tick = 0
        self.active = {}
        self.start_times = {}

    def __enter__(self):
        ctx = mp.get_context("spawn")
        try:
            for i in range(self.n):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=worker, args=(child, i, self.root, os.getpid()), daemon=True)
                p.start()
                self.procs.append(p)
                self.pipes.append(parent)
                child.close()
            return self
        except BaseException:
            self.close(True)
            raise

    def close(self, force):
        for p, pipe in zip(self.procs, self.pipes):
            if force and p.is_alive():
                p.terminate()
            elif not force:
                try:
                    pipe.send(None)
                except (EOFError, BrokenPipeError, OSError):
                    pass
        for p, pipe in zip(self.procs, self.pipes):
            p.join(timeout=8)
            if p.is_alive():
                p.kill()
                p.join()
            pipe.close()

    def __exit__(self, exc_type, *_):
        self.close(exc_type is not None)

    def send(self, i, kind, cfg):
        if i in self.active:
            raise RuntimeError("Busy worker")
        self.pipes[i].send((kind, cfg))
        self.active[i] = cfg["name"] if kind == "job" else kind
        self.start_times[i] = time.monotonic()
        if kind == "job":
            self.event(i, "start")

    def event(self, i, event):
        path = self.root / "events.csv"
        first = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.writer(f)
            if first:
                w.writerow(["utc", "slot", "job", "event", "wall_sec"])
            w.writerow(
                [
                    utc(),
                    i + 1,
                    self.active[i],
                    event,
                    round(time.monotonic() - self.start_times[i], 3),
                ]
            )

    def receive(self, expected="done", exclude=()):
        while True:
            now = time.monotonic()
            if now >= self.next_tick:
                tick(self.root, self.spec["cpu"])
                self.next_tick = now + 8
            for i, p in enumerate(self.procs):
                if p.exitcode is not None and not self.pipes[i].poll():
                    raise RuntimeError(f"Процесс {i + 1} завершился с кодом {p.exitcode}")
            conns = [self.pipes[i] for i in self.active if i not in exclude]
            if not conns:
                raise RuntimeError("No processes to wait for")
            ready = wait(conns, timeout=1)
            if not ready:
                continue
            conn = ready[0]
            i = self.pipes.index(conn)
            try:
                state, value = conn.recv()
            except EOFError:
                raise RuntimeError(f"Потеряна связь с процессом {i + 1}") from None
            if state == "oom":
                raise GPUFull(value)
            if state != expected:
                raise RuntimeError(f"Процесс {i + 1}, {self.active[i]}: {value}")
            if state == "done":
                if self.active[i] not in ("probe", "timing"):
                    self.event(i, "done" if value else "paused")
                self.active.pop(i)
            return i, value

    def calibrate(self):
        cfg = next(j for j in self.spec["jobs"] if j["family"] == "gap_hard")
        rates = {}
        trials = []
        for n in range(1, self.n + 1):
            if (self.root / "STOP").exists():
                return None
            announce(f"Проверка скорости, процессов {n}")
            for i in range(n):
                self.send(i, "probe", cfg)
            ready = set()
            while len(ready) < n:
                i, _ = self.receive("ready", ready)
                ready.add(i)
            for i in range(n):
                self.pipes[i].send("go")
            measured = [self.receive()[1] for _ in range(n)]
            elapsed = max(r["seconds"] for r in measured)
            rates[n] = sum(r["documents"] for r in measured) / elapsed
            trials.append(dict(processes=n, docs_per_second=rates[n], workers=measured))
            announce(f"Процессов {n} | {rates[n]:.1f} документов в секунду")
        best = choose_speed(rates)
        save(
            self.root / "pilot.json",
            dict(trials=trials, chosen=best, speedup=rates[best] / rates[1]),
        )
        announce(f"Выбрано процессов {best}, ускорение на пробе {rates[best] / rates[1]:.2f}x")
        return best
