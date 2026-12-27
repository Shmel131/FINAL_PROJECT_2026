"""Supervised queue. Single training process, independent GPU watchdog, restartable blocks."""
import argparse
import csv
import fcntl
import gc
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from contextlib import ExitStack

from crossval.report import completed
from night.plan import ROOT, WORK, announce, read, save
from .protocol import freeze, jobs, output, spec_for
from .report import pack, summarize


def utc():
    return time.strftime('%FT%TZ', time.gmtime())


def gpu():
    keys = 'temperature.gpu,power.draw,power.limit,utilization.gpu,memory.used,memory.free'
    row = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu='+keys,
                                    '--format=csv,noheader,nounits'], text=True, timeout=12)
    return [float(v) if v.strip() not in ('N/A','[N/A]') else None for v in row.strip().split(',')]


def guard(values, free, starting=False):
    if free < (4 if starting else 1.5):
        raise RuntimeError(f"Свободно {free:.2f} ГиБ. Нужно 4 ГиБ при запуске, резерв во время работы 1,5 ГиБ.")
    if values is None:
        return
    temp, _, limit, _, _, vram = values
    if limit is None or not (0 < limit <= 200.1):
        raise RuntimeError("Установи sudo nvidia-smi -i 0 -pl 200 и проверь power.limit")
    if temp is None or not 0 <= temp < 78:
        raise RuntimeError(f"GPU 0, температура {temp}. Проверь охлаждение.")
    if starting and (vram is None or vram < 10240):
        raise RuntimeError("Освободи не менее 10 ГиБ видеопамяти на GPU 0.")


def tick(root, cpu, starting=False):
    free = shutil.disk_usage(WORK).free / 2**30
    values = None if cpu else gpu()
    if not cpu and not starting:
        path = root/'gpu.csv'
        first = not path.exists()
        with path.open('a', newline='') as f:
            w = csv.writer(f)
            if first:
                w.writerow(['utc','temp_c','watts','limit_w','gpu_pct','used_mib','free_mib','free_gib'])
            w.writerow([utc(),*values,round(free,3)])
    guard(values, free, starting)
    if starting:
        announce(f"Диск {free:.1f} ГиБ свободно" + ("" if cpu else
                 f" | GPU 0 {values[0]:.0f} °C, лимит {values[2]:.0f} Вт, свободно {values[-1]:.0f} МиБ"))


def mark(root, state, **extra):
    file = root/'status.json'
    old = read(file) if file.exists() else {}
    old.pop('error', None)
    old.update(state=state, utc=utc(), **extra)
    save(file, old)
    if state != 'running':
        announce(f"{state} | {old.get('completed',0)}/{old.get('total',0)}")


def train(root, spec):
    import torch
    import transformers
    from .engine import load_fold, run_job
    from transformers.utils import logging
    logging.set_verbosity_error()
    torch.set_num_threads(1 if spec['cpu'] else 2)
    device = torch.device('cpu' if spec['cpu'] else 'cuda:0')
    if not spec['cpu']:
        if not torch.cuda.is_available() or 'sm_70' not in torch.cuda.get_arch_list():
            raise RuntimeError("Нужен PyTorch с поддержкой V100 (sm_70)")
        if torch.cuda.get_device_capability(0) != (7,0) or 'V100' not in torch.cuda.get_device_name(0):
            raise RuntimeError("На GPU 0 ожидалась Tesla V100. Проверь nvidia-smi.")
    save(root/'environment.json', dict(python=platform.python_version(), torch=str(torch.__version__),
          transformers=transformers.__version__, cuda=torch.version.cuda,
          device='CPU smoke' if spec['cpu'] else torch.cuda.get_device_name(0)))
    done = completed(root, spec, verify=True)
    total = len(spec['jobs'])
    for cfg in spec['jobs']:
        if cfg["name"] in done:
            (root/'jobs'/cfg['name']/'resume.pt').unlink(missing_ok=True)
    last_pack = 0
    current = None
    start_n = len(done)
    start = time.monotonic()
    for block in spec['blocks']:
        for cfg in spec['jobs']:
            name, fold = cfg['name'], cfg['fold']
            if cfg['block'] != block or name in done:
                continue
            if (root/'STOP').exists():
                return 'paused'
            mark(root, 'running', completed=len(done), total=total, job=name, block=block)
            announce(f"{len(done)}/{total} | {name}")
            if current != fold:
                if current is not None:
                    del datasets
                    gc.collect()
                datasets, schema = load_fold(spec["folds"][fold-1],root)
                current = fold
            if (root/'STOP').exists() or not run_job(cfg,datasets,root,device,spec,schema):
                return 'paused'
            done[name] = True
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
            finished = len(done)
            eta = (time.monotonic() - start) * (total - finished) / (finished - start_n) / 3600
            mark(root,'running',completed=finished,job=None,rough_hours_left=round(eta,2))
            announce(f"готово {finished}/{total} | грубая оценка остатка {eta:.1f} ч")
            if time.monotonic()-last_pack >= 600 or finished == 1:
                pack(root,spec)
                last_pack=time.monotonic()
        # Do not replace a more complete report on resume with an earlier block.
        record = root/'report.json'
        if not record.is_file() or len(read(record)['complete_seeds']) < block or block==spec['blocks'][-1]:
            mark(root,'aggregating',completed=len(done),total=total,block=block)
            summarize(root,spec,block)
            pack(root,spec)
            announce(f"Готовы сводные таблицы по {block} seed | {root/'results.zip'}")
    if len(done) != total:
        raise RuntimeError('Очередь неполная')
    return 'complete'


def supervised(root,spec,locks):
    root.mkdir(parents=True,exist_ok=True)
    freeze(root,spec)
    done=completed(root,spec,verify=True)
    if len(done)==len(spec['jobs']) and (root/'status.json').exists() and read(root/'status.json')['state']=='complete':
        pack(root,spec)
        announce('Уже завершено: '+str(root/'results.zip'))
        return
    stop=root/'STOP'
    # For a tmux start the launcher clears an earlier pause before spawning the session.
    # Keep any STOP request that arrived during the startup checks.
    if spec['smoke'] or os.environ.get('BRIDGE_LAUNCHED') != '1':
        stop.unlink(missing_ok=True)
    mark(root,'starting',completed=len(done),total=len(spec['jobs']),job=None,rough_hours_left=None)
    for signum in (signal.SIGTERM,signal.SIGINT):
        signal.signal(signum,lambda *_: stop.touch())
    proc=None
    try:
        cmd=[sys.executable,'-u','-m','bridge.main','worker']
        if spec['smoke']:
            cmd.append('--smoke')
        if spec['cpu']:
            cmd.append('--cpu')
        proc=subprocess.Popen(cmd,cwd=ROOT,pass_fds=tuple(f.fileno() for f in locks))
        while proc.poll() is None:
            tick(root,spec['cpu'])
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        if proc.returncode:
            raise RuntimeError(f"Worker завершился с кодом {proc.returncode}, см. queue.log")
        state = read(root/'status.json')['state']
        if state not in ('pausing','finishing'):
            raise RuntimeError('Нет финального статуса')
        mark(root,'paused' if state=='pausing' else 'complete',job=None)
    except BaseException as e:
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        mark(root,'error',error=str(e)[-800:])
        raise
    finally:
        announce('Архив: '+str(pack(root,spec)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=['check','run','worker','plan','pack'])
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--cpu',action='store_true')
    a=p.parse_args()
    if a.cpu and not a.smoke:
        p.error("CPU допускается только для smoke")
    if a.action=='plan':
        rows=jobs([dict(fold=i) for i in range(1,6)],False)
        print(len(rows),'обучений. Завершённых задач на границах блоков:',
              [sum(j['block']<=b for j in rows) for b in sorted({j['block'] for j in rows})])
        return
    root=output(a.smoke,a.cpu)
    if a.action=='worker':
        if os.environ.get("BRIDGE_SUPERVISED") != '1':
            p.error("Используй bridge/start.sh")
        spec=read(root/'plan.json')
        if spec['smoke'] != a.smoke or spec['cpu'] != a.cpu:
            raise ValueError("Неверный план worker")
        state=train(root,spec)
        mark(root,'pausing' if state=='paused' else 'finishing',job=None)
        return
    WORK.mkdir(exist_ok=True)
    with ExitStack() as ctx:
        locks=[]
        prior=(WORK/'data').resolve().parent/'queue.lock'
        for path in {WORK/'queue.lock',prior}:
            if path != WORK/'queue.lock' and not path.exists():
                continue
            lock=ctx.enter_context(path.open('a' if path==WORK/'queue.lock' else 'r'))
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("Уже работает очередь BioNNE. Используй status.") from None
            locks.append(lock)
        if a.action=='pack':
            spec=read(root/'plan.json')
            if len(completed(root,spec,verify=True))==len(spec['jobs']):
                summarize(root,spec,spec['blocks'][-1])
            print(pack(root,spec))
            return
        tick(root,a.cpu,True)
        spec=spec_for(a.smoke,a.cpu)
        if a.action=='check':
            if (root/'plan.json').exists() and read(root/'plan.json')!=spec:
                raise SystemExit("Изменился план старой очереди, файлы сохранены")
            announce(f"Данные и веса проверены. Задач: {len(spec['jobs'])}")
            return
        os.environ['BRIDGE_SUPERVISED']='1'
        supervised(root,spec,locks)


if __name__=='__main__':
    main()
