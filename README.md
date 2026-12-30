# MAGI-2 Base FP8 loader evidence

These records support [vLLM-Omni #13323](https://github.com/vllm-project/vllm-omni/pull/13323). The benchmark covers one complete transformer layer at index 2, with 4,096 routed experts, on a single RTX 6000 Ada. It measures loading into preallocated CUDA tensors through device synchronization. Model allocation, offline conversion, forward execution and service startup are outside the timer.

## Inspect the measurements

| CUDA path | File | Cold NVMe median, 3 trials | Warm median, 2 trials |
| --- | ---: | ---: | ---: |
| Original online conversion at `03fc5b5` | 24.69 GiB | 19.989 s | 3.789 s |
| Online conversion at `1b928e9` | 24.69 GiB | 20.438 s | 3.784 s |
| Serialized FP8 at `1b928e9` | 12.76 GiB | 10.542 s | 1.964 s |

The **48.42%** reduction compares the last two rows using their unrounded cold medians. All three targets were resident together. The original and candidate online loaders produced the same weight and scale bytes as the preconverted file.

- [Every trial and parity event](three_way/measurements.jsonl) includes the path, repeat index, time in milliseconds, file size, Linux page counts and process read bytes. The three paths rotate in order. The first two rounds include a warm load immediately after each cold load.
- [Revisions and hashes](revisions.json) pin the code, model, input and output shards. [Conversion details](three_way/convert.json) include the individual FP8 bank and scale hashes. [GPU samples](three_way/sampling.json) use roles in place of process IDs.
- [First comparison](three_way/paired0.safetensors) and [last comparison](three_way/paired2.safetensors) store all three paths' actual hidden inputs, top-8 IDs, routed outputs and full-layer outputs. The 19 synthetic rows exercised 1,391 distinct experts across 16 heads. The full weight comparison covered all 4,096 experts. The files contain synthetic activations and their outputs. Model weights are excluded.
- A [separate two-path run](results/measurements.jsonl) used four cold trials per path. Its medians are separate from the table. [The accompanying CPU check](results/cpu-smoke.jsonl) found that 29 of 304 token/head positions selected different top-8 sets on CPU and CUDA. The bitwise comparison above is between CUDA paths.

The process first warmed up the CUDA conversion and copy operations with four random expert matrices. There was no full-layer warm-up. Before each cold measurement the harness used file-local `POSIX_FADV_DONTNEED` and required zero resident pages from `mincore`. Index metadata and the drive's own cache could remain warm. Each cold read covered at least the file size in process `read_bytes`. Warm trials were fully resident with zero storage reads. Full loads and parity checks use [the original benchmark code](src/three.py).

## Verify the saved files

From this directory, run the following with Python 3.10 or later. The first command uses only the standard library. It checks the manifest, recalculates timing summaries, checks cache and read-byte conditions, and compares the saved tensor payloads across paths and trials. Full expert comparisons are recorded by the GPU harness. Recomputing those requires the source weights.

```bash
python3 verify_records.py
# Optional CPU/CUDA comparison, requires NumPy
python3 check_devices.py
```

## Reproduce the measurements

Use a fresh directory containing this snapshot. Put a checkout of [the measured revision](https://github.com/vllm-project/vllm-omni/commit/1b928e9e7b10b646e62a5960c99281b3af34e545) in `repo/` with the baseline commit available. Use Linux, vLLM 0.36.0, PyTorch 2.14.0+cu130 and the versions in [revisions.json](revisions.json). Supply the original `model-00004-of-00041.safetensors` from [sand-ai/MAGI-2](https://huggingface.co/sand-ai/MAGI-2/tree/b2622a9d6c127c66ca73d28a73fdd7050f9e171c) under `raw/` on NVMe. Keep the directory private and observe the source model's terms. The converter checks its SHA-256 and keeps a 64 GiB free-space margin.

```bash
export PYTHONPATH="$PWD/repo:$PWD/src:$PWD"
export SSD_ROOT="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p checkpoints tmp evidence runs
git -C repo show 03fc5b510e571e8d39646fd071e219aad431ffb5:vllm_omni/diffusion/models/magi2/modeling.py > baseline_modeling.py
CUDA_VISIBLE_DEVICES="" python src/convert.py
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 LABEL=three python src/three.py --gpu
cp evidence/convert.json runs/three/
python validate_results.py runs/three
```

Run `src/layer.py --gpu` with a separate `LABEL` for the two-path comparison. The CPU converter multiplies the clamped FP32 row maximum by the FP32 reciprocal of 448 to match conversion on the tested GPU. Other devices can round differently. The source and output indexes are restricted to one layer. The replay helper includes only the required fixture imports and source hash checks. The file helper omits network downloads.

## Follow-up regression

[The additional checks](followup/checks.json) cover the test-only revision `e1d283d`. The measured production code remains at `1b928e9`. The isolated CPU run used eight test modules, with repository fixtures copied explicitly, automatic pytest plugin discovery disabled and no repository-wide conftest. All 255 tests passed.

The [fault-injection probe](followup/mutation.py) checks both indexed and whole-tensor loading. It verifies that the test fails on a scale row shift, either wrong padding value, or a silently repaired invalid real row. The [device probe](followup/dlo_device.py) runs three Gloo processes sharing one GPU. It wraps two tiny native routed-expert modules in the distributed layerwise offload backend. Gloo redistributes activations on CPU, rank-local weights and scales move from pinned host buffers to CUDA, and the outputs are compared with resident online conversion. Three rounds give 18 rank/block comparisons. Disabling offload also checks the restored CPU tensors. The check excludes distributed attention, multi-GPU operation, NCCL and full video generation.

For these probes, use the test-only checkout in `repo/` and the same environment variables as above. The device probe needs one allocated CUDA device.

```bash
CUDA_VISIBLE_DEVICES="" python followup/mutation.py
GLOO_SOCKET_IFNAME=lo CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 python followup/dlo_device.py
```

Codex helped prepare the harness, verification scripts and documentation.
