"""Single GPU, independent processes. Start via finish/start.sh on Ubuntu."""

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

from .brief import brief
from .design import dependency, jobs, output, plan
from .heldout import evaluate, finished
from .pool import Pool
from .report import pack, summarize
from .selection import choose, refit_plan


def preflight(cpu):
    free = shutil.disk_usage(WORK).free / 2**30
    values = None if cpu else gpu()
    guard(values, free, starting=True)
    if free < 5:
        raise RuntimeError(f"На диске {free:.1f} ГиБ, нужно минимум 5 ГиБ")
    if not cpu and values[-1] < 24576:
        raise RuntimeError("Для трёх процессов освободи 24 ГиБ памяти на GPU 0.")
    slots = 2 if cpu else 3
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


def elapsed_limit(root, spec):
    return (
        not spec["smoke"]
        and not spec["refit"]
        and (root / "report.json").exists()
        and (
            (root / "FINALIZE").exists()
            or time.time() >= read(root / "budget.json")["cv_cutoff_unix"]
        )
    )


def cleanup(folder, spec, done):
    for j in spec["jobs"]:
        p = folder / "jobs" / j["name"]
        if j["name"] in done:
            (p / "resume.pt").unlink(missing_ok=True)
        for file in ["resume.writing", "best.writing", "oof.tmp"]:
            (p / file).unlink(missing_ok=True)


def stage(root, folder, spec, done):
    n = spec["workers"]
    phase = "refit" if spec["refit"] else "cv"
    stop = root / "STOP"
    total = len(spec["jobs"])
    initial = len(done)
    start = time.monotonic()
    last_pack = start
    mark(
        root,
        "starting",
        phase=phase,
        total=total,
        completed=initial,
        active={},
        workers=n,
        rough_hours_left=None,
    )
    cleanup(folder, spec, done)

    def status(active, block):
        elapsed = time.monotonic() - start
        eta = (
            round(elapsed / 3600 * (total - len(done)) / (len(done) - initial), 2)
            if len(done) > initial
            else None
        )
        mark(
            root,
            "running",
            phase=phase,
            completed=len(done),
            total=total,
            workers=n,
            block=block,
            active={str(i + 1): v for i, v in active.items()},
            rough_hours_left=eta,
        )

    with Pool(folder, spec, n) as pool:
        for block in spec["blocks"]:
            for f in spec["folds"]:
                pending = [
                    j
                    for j in spec["jobs"]
                    if j["block"] == block and j["fold"] == f["fold"] and j["name"] not in done
                ]
                while pending or pool.active:
                    expired = elapsed_limit(root, spec)
                    for i in range(n):
                        if stop.exists() or expired:
                            break
                        if i in pool.active:
                            continue
                        cfg = pick(pending, done, pool.active, 1 if spec["cpu"] else 2)
                        if cfg:
                            pending.remove(cfg)
                            pool.send(i, "job", cfg)
                    if not pool.active:
                        if stop.exists():
                            return False
                        if expired:
                            announce("Завершаю CV. Фиксирую последний полный блок.")
                            return True
                        raise RuntimeError("Нет готовых задач")
                    status(pool.active, block)
                    active = dict(pool.active)
                    slot, ok = pool.receive()
                    if ok:
                        job = active[slot]
                        if not (folder / "jobs" / job / "finished.json").is_file():
                            raise RuntimeError(job)
                        done.add(job)
                        announce(f"{phase} | Готово {len(done)}/{total} | {job} | процессов {n}")
                    elif not stop.exists():
                        raise RuntimeError("Неожиданная пауза")
                    status(pool.active, block)
                    if time.monotonic() - last_pack > 600 or len(done) == 1:
                        pack(root, spec)
                        last_pack = time.monotonic()
                if stop.exists():
                    return False
            if not spec["refit"] and (
                not (root / "report.json").is_file()
                or len(read(root / "report.json")["complete_seeds"]) < block
            ):
                mark(root, "aggregating", active={}, block=block)
                summarize(root, spec, block)
                pack(root, spec)
                announce(f"Сводка по {block} seed готова.")
        if len(done) != total:
            raise RuntimeError("Неполная очередь")
    return True


def execute(root, spec):
    target = root / "final"
    target.mkdir(exist_ok=True)
    stop = root / "STOP"
    if not os.getenv("FINISH_TMUX"):
        stop.unlink(missing_ok=True)

    def pause(*_):
        stop.touch()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, pause)
    if not (root / "budget.json").exists():
        save(
            root / "budget.json",
            dict(started=utc(), cv_cutoff_unix=time.time() + spec["cv_hours"] * 3600),
        )
    try:
        cv_done = set(completed(root, spec, verify=True))
        if not (root / "selection.json").is_file():
            if not stage(root, root, spec, cv_done) or stop.exists():
                return False
        choice = choose(root, spec)
        announce(
            f"Выбор по CV зафиксирован: {choice['selected']}, запусков в сводке {choice['cv_jobs_used']}"
        )
        final = refit_plan(spec, choice)
        freeze(target, final)
        done = set(finished(target, final))
        total = len(final["jobs"])
        if len(done) < total:
            if (target / "predictions_locked.json").exists():
                raise RuntimeError("Предсказания уже зафиксированы, проверь файлы")
            if stop.exists() or not stage(root, target, final, done):
                return False
        if stop.exists():
            return False
        mark(
            root,
            "scoring",
            phase="smoke_dev" if spec["smoke"] else "test",
            completed=total,
            total=total,
            active={},
            workers=0,
            rough_hours_left=None,
        )
        evaluated = evaluate(target, final)
        pack(root, spec)
        if not spec["smoke"] and not (target / "solo_timing.csv").exists():
            if stop.exists():
                return False
            mark(root, "timing", phase="dev_latency", active={}, workers=1)
            with Pool(target, final, 1) as pool:
                pool.send(0, "timing", dict(fold=1))
                if not pool.receive()[1]:
                    return False
        brief(root)
        mark(
            root,
            "complete",
            phase="finished",
            active={},
            workers=0,
            completed=total,
            total=total,
            cv_done=len(cv_done),
            cv_used=choice["cv_jobs_used"],
            selected=choice["selected"],
            evaluated=evaluated["split"],
        )
        return True
    except BaseException as e:
        mark(root, "error", error=str(e)[-1100:], active={})
        raise
    finally:
        if (
            stop.exists()
            and (root / "status.json").exists()
            and read(root / "status.json")["state"] not in ("complete", "error")
        ):
            mark(root, "paused", active={}, workers=0, rough_hours_left=None)
        announce("Архив " + str(pack(root, spec)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["run", "check", "plan", "pack"])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    if a.cpu and not a.smoke:
        p.error("CPU только для smoke")
    if a.action == "plan":
        q = jobs([dict(fold=i) for i in range(1, 6)], False)
        print(
            "CV",
            len(q),
            "границы сводок",
            [sum(j["block"] <= b for j in q) for b in sorted({j["block"] for j in q})],
            "финал 24 или 31. Лимит 3 процесса.",
        )
        return
    root = output(a.smoke, a.cpu)
    WORK.mkdir(exist_ok=True)
    with ExitStack() as ctx:
        lock_all(ctx)
        if a.action == "pack":
            print(pack(root, read(root / "plan.json")))
            return
        preflight(a.cpu)
        spec = plan(a.smoke, a.cpu)
        if a.action == "check":
            if (root / "plan.json").exists() and read(root / "plan.json") != spec:
                raise ValueError("План или код изменились. Существующие результаты сохранены.")
            announce("Хеши входов совпадают. Задач CV " + str(len(spec["jobs"])))
            return
        root.mkdir(parents=True, exist_ok=True)
        freeze(root, spec)
        execute(root, spec)


if __name__ == "__main__":
    main()
