# Concurrent CPU model training

Benchmarks the **aggregate throughput of training independent, small PyTorch MLPs** on one CPU machine. It varies the number of worker processes and PyTorch CPU threads per worker. This is a synthetic scaling workload, not a benchmark of a real TorchBench model.

Run from the TorchBench repository root:

```bash
python run_benchmark.py multi_model_train \
  --models 8 --steps 500 --workers 1,2,4,8 \
  --threads-per-worker 1 --repeats 5
```

Repeat with `--threads-per-worker 2` or `4` to study inter-model versus intra-model parallelism. The optional `--size`, `--batch-size`, and `--data-batches` flags control the workload, and `--output PATH` chooses the metrics file.

Each model gets a deterministic initialization (`seed + model_id`) and trains on the same precomputed, read-only CPU batches. All worker configurations execute the same total training work. The worker processes are started and warmed before timing; **timed wall time includes task dispatch, model/optimizer creation, forward and backward passes, and optimizer updates**. Reported throughput is aggregate optimizer steps per second. Results are written in the standard TorchBench userbenchmark JSON shape.

This benchmark intentionally does **not** implement data-layout comparisons, CPU affinity, batch barriers, thread-policy tuning, or automatic configuration selection. Those are separate experiments, not requirements of the core concurrent-training workload.

Run tests:

```bash
python -m unittest userbenchmark.multi_model_train.test_run -v
```

**Interpretation:** Results depend on hardware, runtime, and background load. A worker/thread combination faster on one machine is not necessarily optimal elsewhere. This benchmark does not measure cache miss rates or memory latency.
