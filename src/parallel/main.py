"""Single GPU, independent processes. Start via parallel/start.sh on Ubuntu."""

import argparse
import fcntl
import os
import shutil
import signal
import time
from contextlib import ExitStack

from bridge.main import gpu, guard, mark, utc
from bridge.protocol import freeze
from crossval.report import completed
from night.plan import WORK, announce, read, save

from .design import dependency, jobs, output, plan, safe_slots
from .pool import GPUFull, Pool
from .report import pack, summarize


def preflight(cpu):
    free = shutil.disk_usage(WORK).free / 2**30
    values = None if cpu else gpu()
    guard(values, free, starting=True)
    if free < 6:
        raise RuntimeError(f"На диске {free:.1f} ГиБ, нужно минимум 6 ГиБ")
    slots = 2 if cpu else safe_slots(values[-1])
    announce(f"Свободно {free:.1f} ГиБ на диске, доступно процессов до {slots}")
    return slots


def lock_all(ctx):
    paths = {WORK / "queue.lock"}
    old = (WORK / "data").resolve().parent / "queue.lock"
    if old.is_file():
        paths.add(old)
    for path in sorted(paths):
        f = ctx.enter_context(path.open("a" if path == WORK / "queue.lock" else "r"))
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Уже запущена очередь. Проверь status.") from None


def pick(pending, done, active, limit):
    teachers = sum("_joint_s" in x for x in active.values())
    for j in pending:
        if j["family"] == "joint" and teachers >= limit:
            continue
        if all(k in done for k in dependency(j)):
            return j
    return None


def snapshot(root, done, total, active, n, block, start, initial):
    elapsed = time.monotonic() - start
    eta = (
        round(elapsed / 3600 * (total - len(done)) / (len(done) - initial), 2)
        if len(done) > initial
        else None
    )
    mark(
        root,
        "running",
        completed=len(done),
        total=total,
        workers=n,
        block=block,
        active={str(i + 1): job for i, job in active.items()},
        rough_hours_left=eta,
    )


def scheduling(root, spec, pool, n, done):
    stop = root / "STOP"
    total = len(spec["jobs"])
    start = time.monotonic()
    initial = len(done)
    lastpack = 0
    teacher_limit = 1 if spec["cpu"] else 2
    for block in spec["blocks"]:
        for f in spec["folds"]:
            k = f["fold"]
            pending = [
                j
                for j in spec["jobs"]
                if j["block"] == block and j["fold"] == k and j["name"] not in done
            ]
            while pending or pool.active:
                for i in range(n):
                    if stop.exists():
                        break
                    if i in pool.active:
                        continue
                    cfg = pick(pending, done, pool.active, teacher_limit)
                    if cfg:
                        pending.remove(cfg)
                        pool.send(i, "job", cfg)
                if not pool.active:
                    if stop.exists():
                        return "paused"
                    raise RuntimeError("Нет готовых задач, проверь зависимости")
                snapshot(root, done, total, pool.active, n, block, start, initial)
                active = dict(pool.active)
                slot, ok = pool.receive()
                if ok:
                    name = active[slot]
                    if not (root / "jobs" / name / "finished.json").is_file():
                        raise RuntimeError("Нет отметки завершения " + name)
                    done.add(name)
                    announce(f"Готово {len(done)}/{total} | {name} | процессов {n}")
                elif not stop.exists():
                    raise RuntimeError("Процесс остановился вне паузы")
                snapshot(root, done, total, pool.active, n, block, start, initial)
                if time.monotonic() - lastpack >= 600 or len(done) == 1:
                    pack(root, spec)
                    lastpack = time.monotonic()
            if stop.exists():
                return "paused"
            if (
                k == 1
                and block == 1
                and not spec["smoke"]
                and not (root / "solo_timing.csv").exists()
            ):
                mark(root, "timing", active={}, workers=1)
                pool.send(0, "timing", dict(fold=1))
                if not pool.receive()[1]:
                    return "paused"
        if (
            not (root / "report.json").is_file()
            or len(read(root / "report.json")["complete_seeds"]) < block
        ):
            mark(root, "aggregating", completed=len(done), active={}, block=block)
            summarize(root, spec, block)
            pack(root, spec)
            announce(f"Сводка по {block} seed готова. {root / 'results.zip'}")
    if len(done) != total:
        raise RuntimeError("Неполный набор результатов")
    return "complete"


def run(root, spec, cap, requested):
    stop = root / "STOP"
    if not os.getenv("PARALLEL_TMUX"):
        stop.unlink(missing_ok=True)

    def pause(*_):
        stop.touch()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, pause)
    total = len(spec["jobs"])
    pilot = root / "pilot.json"
    automatic = not spec["smoke"] and not requested
    if requested:
        cap = min(requested, cap)
    elif spec["smoke"]:
        cap = min(2, cap)
    elif pilot.exists():
        cap = min(cap, read(pilot)["chosen"])
    if (root / "memory_cap.json").exists():
        cap = min(cap, read(root / "memory_cap.json")["max_workers"])
    state = "paused"
    try:
        while True:
            done = set(completed(root, spec, verify=True))
            for j in spec["jobs"]:
                path = root / "jobs" / j["name"]
                if j["name"] in done:
                    (path / "resume.pt").unlink(missing_ok=True)
                for file in ["resume.writing", "best.writing", "oof.tmp"]:
                    (path / file).unlink(missing_ok=True)
            if (
                len(done) == total
                and (root / "report.json").exists()
                and read(root / "report.json")["final"]
            ):
                state = "complete"
                break
            if stop.exists():
                break
            mark(
                root,
                "starting",
                completed=len(done),
                total=total,
                active={},
                workers=cap,
                rough_hours_left=None,
            )
            try:
                with Pool(root, spec, cap) as pool:
                    n = cap
                    if automatic and not pilot.exists():
                        mark(root, "calibrating")
                        n = pool.calibrate()
                        if not n:
                            break
                    cap = n
                    state = scheduling(root, spec, pool, n, done)
                break
            except GPUFull:
                if cap == 1 or spec["cpu"]:
                    raise
                cap -= 1
                announce(f"Не хватило видеопамяти. Возобновляю с лимитом {cap} процессов.")
                save(root / "memory_cap.json", dict(max_workers=cap, utc=utc()))
                time.sleep(3)
        mark(
            root,
            state,
            active={},
            completed=len(completed(root, spec, verify=True)),
            total=total,
            rough_hours_left=None,
        )
    except BaseException as e:
        mark(root, "error", error=str(e)[-1100:], completed=len(completed(root, spec)), total=total)
        raise
    finally:
        announce("Архив " + str(pack(root, spec)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["run", "check", "plan", "pack"])
    p.add_argument("--workers", type=int, choices=[0, 1, 2, 3], default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    if a.cpu and not a.smoke:
        p.error("CPU доступен только для smoke")
    if a.action == "plan":
        q = jobs([dict(fold=i) for i in range(1, 6)], False)
        print(
            "Обучений",
            len(q),
            "Границы сводок",
            [sum(j["block"] <= b for j in q) for b in sorted({j["block"] for j in q})],
        )
        return
    root = output(a.smoke, a.cpu)
    WORK.mkdir(exist_ok=True)
    with ExitStack() as ctx:
        lock_all(ctx)
        if a.action == "pack":
            spec = read(root / "plan.json")
            done = completed(root, spec, verify=True)
            possible = [
                b
                for b in spec["blocks"]
                if all(j["name"] in done for j in spec["jobs"] if j["block"] <= b)
            ]
            if possible:
                summarize(root, spec, max(possible))
            print(pack(root, spec))
            return
        cap = preflight(a.cpu)
        spec = plan(a.smoke, a.cpu)
        if a.action == "check":
            if (root / "plan.json").exists() and read(root / "plan.json") != spec:
                raise ValueError("План или код изменились. Существующие результаты сохранены.")
            announce("Хеши входов совпадают. Обучений " + str(len(spec["jobs"])))
            return
        root.mkdir(parents=True, exist_ok=True)
        freeze(root, spec)
        run(root, spec, cap, a.workers)


if __name__ == "__main__":
    main()
