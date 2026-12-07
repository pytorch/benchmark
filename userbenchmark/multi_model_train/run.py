"""Measure CPU throughput when training independent PyTorch models concurrently."""

import argparse
import json
import math
import multiprocessing as mp
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List

import torch
from torch import nn

from userbenchmark.utils import get_default_output_json_path, get_output_json

NAME = "multi_model_train"
_INPUTS = None
_TARGETS = None
_STEPS = 0
_SIZE = 0
_SEED = 0


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _worker_counts(text):
    try:
        counts = [int(x) for x in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected counts like 1,2,4") from exc
    if not counts or 1 not in counts or any(n < 1 for n in counts):
        raise argparse.ArgumentTypeError("include baseline 1 and positive worker counts")
    if len(counts) != len(set(counts)):
        raise argparse.ArgumentTypeError("worker counts must be distinct")
    return counts


def _init_worker(threads, steps, size, seed, inputs, targets):
    global _INPUTS, _TARGETS, _STEPS, _SIZE, _SEED
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    _INPUTS, _TARGETS = inputs, targets
    _STEPS, _SIZE, _SEED = steps, size, seed
    # Warm up the optimizer/autograd path once in every process.
    warm = nn.Linear(size, 8)
    optimizer = torch.optim.SGD(warm.parameters(), lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    warm(inputs[0]).square().mean().backward()
    optimizer.step()


def _train_model(model_id):
    # The seed depends only on the model, not its assigned worker.
    torch.manual_seed(_SEED + model_id)
    model = nn.Sequential(
        nn.Linear(_SIZE, _SIZE), nn.ReLU(),
        nn.Linear(_SIZE, _SIZE), nn.ReLU(),
        nn.Linear(_SIZE, 8),
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss = None
    for step in range(_STEPS):
        batch = step % len(_INPUTS)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(_INPUTS[batch])
        loss = nn.functional.mse_loss(prediction, _TARGETS[batch])
        loss.backward()
        optimizer.step()
    return float(loss.detach())


def _ready(_):
    return os.getpid()


def run(args: List[str]):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=_positive_int, default=8)
    parser.add_argument("--steps", type=_positive_int, default=200)
    parser.add_argument("--workers", type=_worker_counts, default=[1, 2, 4])
    parser.add_argument("--threads-per-worker", type=_positive_int, default=1)
    parser.add_argument("--batch-size", type=_positive_int, default=64)
    parser.add_argument("--size", type=_positive_int, default=128)
    parser.add_argument("--data-batches", type=_positive_int, default=16)
    parser.add_argument("--repeats", type=_positive_int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args(args)
    if max(options.workers) > options.models:
        parser.error("worker count cannot exceed model count")

    generator = torch.Generator().manual_seed(options.seed)
    inputs = torch.randn(options.data_batches, options.batch_size,
                         options.size, generator=generator).share_memory_()
    targets = torch.randn(options.data_batches, options.batch_size,
                          8, generator=generator).share_memory_()

    timings = {}
    checksums = {}
    context = mp.get_context("spawn")
    for workers in options.workers:
        samples = []
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_init_worker,
            initargs=(options.threads_per_worker, options.steps,
                      options.size, options.seed, inputs, targets),
        ) as pool:
            # Exclude process startup and initial PyTorch operator initialization.
            list(pool.map(_ready, range(workers * 2)))
            for trial in range(options.repeats):
                start = time.perf_counter()
                losses = list(pool.map(_train_model, range(options.models)))
                elapsed = time.perf_counter() - start
                if not all(math.isfinite(v) for v in losses):
                    raise RuntimeError("training produced non-finite loss")
                samples.append(elapsed)
                checksums[(workers, trial)] = sum(losses)
                print(f"trial={trial + 1}/{options.repeats} "
                      f"workers={workers}: {elapsed:.3f}s", flush=True)
        timings[workers] = statistics.median(samples)

    reference = next(iter(checksums.values()))
    if not all(math.isclose(v, reference, rel_tol=1e-5, abs_tol=1e-6)
               for v in checksums.values()):
        raise RuntimeError("worker configurations produced different losses")

    baseline = timings[1]
    total_steps = options.models * options.steps
    metrics = {}
    for workers in options.workers:
        seconds = timings[workers]
        prefix = f"workers_{workers}"
        metrics[f"{prefix}_seconds"] = seconds
        metrics[f"{prefix}_steps_per_second"] = total_steps / seconds
        metrics[f"{prefix}_speedup"] = baseline / seconds
        print(f"workers={workers}: {seconds:.3f}s, "
              f"{total_steps / seconds:.1f} steps/s, "
              f"speedup={baseline / seconds:.2f}x")

    result = get_output_json(NAME, metrics)
    result["environ"].update({
        "device": "cpu", "models": options.models,
        "steps_per_model": options.steps,
        "threads_per_worker": options.threads_per_worker,
        "batch_size": options.batch_size, "model_size": options.size,
        "data_batches": options.data_batches,
        "workers": options.workers, "repeats": options.repeats,
        "seed": options.seed,
    })
    path = options.output or Path(get_default_output_json_path(NAME))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Metrics written to", path)
    return result


if __name__ == "__main__":
    import sys
    run(sys.argv[1:])
