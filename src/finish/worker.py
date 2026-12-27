"""Spawned process. Its CUDA context, optimizer and RNG are private."""

import gc
import os
import platform
import signal
import traceback

from crossval.design import sha
from night.plan import announce, read, save, table


def timing(root, spec, datasets, schema, device):
    """One worker at a time. Fold 1, seed 42, fixed dev set."""
    import torch

    import train as base

    from .model import make

    rows = []

    for j in spec["jobs"]:
        if not j["retain"]:
            continue
        if (root.parent / "STOP").exists():
            return False
        folder, tok, docs = datasets[j["family"] != "joint"]
        checkpoint = root / "jobs" / j["name"] / "best.pt"
        if sha(checkpoint) != read(checkpoint.parent / "summary.json")["sha256"]:
            raise ValueError("Wrong timing checkpoint")
        payload = base.read_state(checkpoint)
        assert payload["config"] == j
        model = make(j, folder, device)
        model.load_state_dict(payload["model"])
        model.eval()
        with torch.no_grad():
            r = base.benchmark(model, docs["dev"], tok, device)
        rows.append(dict(family=j["family"], job=j["name"], **r))
        del model, payload
    if rows:
        table(root / "solo_timing.csv", rows)
    return True


def worker(conn, rank, root, parent_pid):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # Linux: stop the CUDA child even if the supervisor is killed without cleanup.
    if platform.system() == "Linux":
        import ctypes

        ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0)
        if os.getppid() != parent_pid:
            return
    try:
        import torch
        import transformers
        from transformers.utils import logging

        from bridge.engine import load_fold

        from .engine import run_job

        logging.set_verbosity_error()
        torch.set_num_threads(1)
        spec = read(root / "plan.json")
        device = torch.device("cpu" if spec["cpu"] else "cuda:0")
        if not spec["cpu"]:
            if not torch.cuda.is_available() or "sm_70" not in torch.cuda.get_arch_list():
                raise RuntimeError("Нужен PyTorch с поддержкой sm_70")
            if torch.cuda.get_device_capability(0) != (
                7,
                0,
            ) or "V100" not in torch.cuda.get_device_name(0):
                raise RuntimeError("Ожидается V100 на GPU 0")
        if rank == 0:
            save(
                root / "environment.json",
                dict(
                    python=platform.python_version(),
                    torch=str(torch.__version__),
                    cuda=torch.version.cuda,
                    transformers=transformers.__version__,
                    device="CPU smoke" if spec["cpu"] else torch.cuda.get_device_name(0),
                ),
            )
        current = None
        datasets = schema = None
        while True:
            msg = conn.recv()
            if msg is None:
                break
            action, cfg = msg
            if current != cfg["fold"]:
                if current is not None:
                    datasets = schema = None
                    gc.collect()
                current = cfg["fold"]
                if spec["refit"]:
                    from .heldout import prepare_blind

                    datasets, schema = prepare_blind(spec)
                else:
                    datasets, schema = load_fold(spec["folds"][current - 1], root)
            if action == "timing":
                out = timing(root, spec, datasets, schema, device)
            elif action == "job":
                announce(f"процесс {rank + 1} | {cfg['name']}")
                out = run_job(cfg, datasets, root, device, rank)
            else:
                raise ValueError(action)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            conn.send(("done", out))
    except (EOFError, BrokenPipeError):
        return
    except Exception as err:
        oom = type(err).__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(err)
        detail = traceback.format_exc()
        print(detail, flush=True)
        conn.send(("oom" if oom else "error", detail[-2500:]))
    finally:
        conn.close()
