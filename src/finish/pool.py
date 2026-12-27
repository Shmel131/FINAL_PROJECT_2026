"""Cooperative scheduler. A single supervisor is the owner of the queue and output ZIP."""

import csv
import multiprocessing as mp
import os
import time
from multiprocessing.connection import wait

from bridge.main import tick, utc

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
                if self.active[i] != "timing":
                    self.event(i, "done" if value else "paused")
                self.active.pop(i)
            return i, value
