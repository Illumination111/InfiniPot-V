# Native Qwen2.5-VL streaming adapter

Use `biocache_adapt.QwenStreamAdapter` for the common Qwen2.5-VL backbone. Each fork contains a standalone runtime and a method-specific `qwen_policy.py`. Original upstream and legacy entry points remain available.

## Selecting a local checkpoint

Run `python -m biocache_adapt.qwen_stream --help` from this fork. Pass the model directory with `--model-path`. The adapter reads its configuration to select the backbone. SmolVLM2-500M, InternVL3.5-1B, Qwen3-VL-2B-Instruct and Qwen2.5-VL-3B-Instruct use Transformers 4.57.3. InternVL also uses timm and einops. For Qwen3.5-2B, use a separate environment with Transformers 5.3.0 for its hybrid attention cache.

## Environment and tests

Python 3.11, PyTorch 2.7.1+cu128, Transformers 4.57.3. GPU inference uses frozen BF16 weights and native SDPA, GQA, vision encoding and MRoPE.

```bash
conda activate biocache
pip install -r biocache_adapt/requirements-qwen.txt
CUDA_VISIBLE_DEVICES='' QWEN_TEST_PROCESSOR=/path/to/Qwen2.5-VL-3B-Instruct \
  python -m biocache_adapt.test_qwen_stream
```

Tests run a randomly initialized tiny **real Qwen2.5-VL** on CPU; only the processor/tokenizer files are loaded from the given checkpoint. They exercise repeated eviction on a native non-square 10×18 merged grid, per-layer K/V lineage, sparse per-head TaR, masked VaN pooling and CV selection, explicit and fallback prompts, causal masks, real PTS, odd tails, query rollback, stream reset, dialogue chronology, and storage-budget failures. CPU affinity and frozen weights are checked. Full-checkpoint benchmark quality and latency validation remain pending.

## Usage

```python
from biocache_adapt import QwenStreamAdapter, StreamConfig
adapter = QwenStreamAdapter.load(StreamConfig(
    model_path="/publicdata/model/Qwen2.5-VL-7B-Instruct", device="cuda:0"))
adapter.open_stream("video-id")
adapter.prefill_until(1.0, [(0.0, image0), (1.0, image1)])  # PIL RGB
answer = adapter.answer({"question": "What happened?", "query_time": 1.0})
# Insert only explicitly visible benchmark conversation events:
adapter.inject_dialogue(1.0, "assistant", answer)
report = adapter.close_stream()
adapter.dispose()
```

Prepare ordered `frames.jsonl` (`timestamp`, `frame_path`) and `queries.jsonl` (`query_time`, `question`; optional `query_id`, `prompt`, `options`, `multiple`). A supplied `prompt` is passed as-is inside the normal chat-template boundaries; `options` still controls parsing but is not appended again. Fallback choice prompts normalize matching existing labels (`A.`, `A)`, `(A)`, etc.). Frame paths are relative to the manifest. Timestamps are actual video PTS in seconds; the benchmark driver performs common 1-fps sampling. Adapters consume external frames and never seek source videos.

```bash
python -m biocache_adapt.qwen_stream \
  --model-path /publicdata/model/Qwen2.5-VL-7B-Instruct \
  --device cuda:0 --frames-jsonl frames.jsonl --queries-jsonl queries.jsonl \
  --output outputs/qwen_answers.jsonl --max-new-tokens 256
```

`--config settings.json` overrides `StreamConfig` fields, including method parameters and optional `total_budget_bytes`; its values take precedence over CLI values. Resolved settings appear in every output record.

## Common protocol

- Batch 1, greedy decoding, no repetition penalty, at most 256 new tokens, all native EOS IDs.
- RGB, preserve aspect ratio, maximum 153,664 pixels, dimensions divisible by 28. The minimum representable side is 28 pixels; normal benchmark-sized inputs are downscaled only.
- Consume two visible frames per Qwen temporal patch. At an odd-tail query, privately repeat the last visible frame. Never commit it twice or read the next frame early.
- Spatial positions use native MRoPE. Temporal positions use real first-frame PTS times the model's `tokens_per_second` (2 for the target 7B checkpoint). Retained keys preserve source rotation. Text positions start above the maximum source coordinate.
- Questions are absent from history prefill; query/generated KV is private. Explicit dialogue events are checked against query time and replayed in the query branch. Answers are not automatically added. Judge references and future messages must never be injected.
- LiveVLM/StreamingTOM select history at each native attention layer using its real current Q. A correctly sized causal mask hides later question tokens after selection. Native model forward functions are preserved.
- Restrict the process and existing compute threads to the same maximum two CPU cores; cap PyTorch/BLAS at two threads. External video decoding must apply the same cap.
- Choice parsing requires the exact option set. Ambiguous, invalid and out-of-range outputs remain invalid. Return open responses to the official task scorer unchanged. Benchmark-specific judges and tool environments belong in the benchmark driver.

## Memory and budgets

`report()` separates common model weights, extra static state and persistent history. History includes CPU/GPU KV, archives, representatives, indices, decoded pending frames, metadata and explicit dialogue. Tensor/NumPy backing storage is deduplicated. Python metadata uses a recursive `sys.getsizeof` estimate. Reports also include process RSS/PSS/swap and lifetime peak RSS, disk history (zero here), device CUDA allocated/reserved peaks, phase wall time, observed prepared-vision/query-KV workspace bytes and resolved configuration. `temporary_state()` exposes live query KV and Query observations; operator-internal intermediates are covered by allocator/process peaks. Failed CLI runs write a separate `*.failure.json` record before exiting with an error.

CUDA peaks include model weights and query workspaces. Phase wall time is measured on the host: synchronized CUDA profiling is required for latency claims. Python metadata is an estimate rather than an allocator census.

Defaults track native growth; they are **not equal-total-byte budgets**. Retrieval token limits do not cap CPU/quantized archives. Optional `total_budget_bytes` raises `MemoryError` and records a violation when persistent plus extra static storage exceeds the cap. It does not silently alter method eviction or truncate archives. Calibrate method controls against actual total bytes before comparison and mark over-budget runs as failures. Tiny-model storage numbers are test diagnostics.

## Method integration

`StreamConfig()` keeps the historical selector (`coordinate_aware=false`, `adaptive_pooling=false`, `tar_ratio=0.5`, `query_ratio=0.25`) and 6,000-token cap including the system prefix. This legacy selector assumes full raster groups even after sparse selections; keep it for historical comparisons. The small-budget TaR split is clamped to avoid negative Top-K and empty recent queries. Adaptive pooling requires coordinate-aware mode; set `adaptive_pooling=false` for an unpooled VaN comparison with the same coordinate-aware TaR and budgets.

### StreamingBench primary Qwen2.5-VL-3B configuration

Pass [`streamingbench_primary.json`](streamingbench_primary.json) to `--config` or pass its contents as the `config` dictionary to `biocache_adapt.streamingbench.load`. Select the local Qwen2.5-VL-3B-Instruct checkpoint, 1 FPS externally sampled frames, 153,664 max pixels and 16 new tokens. The method preset opts in to coordinate-aware TaR and adaptive VaN with `tar_ratio=0.5`, `query_ratio=0.125`, `max_visual_tokens=4096` (trigger), and `target_visual_tokens=3072` (retained).

Thresholds exclude the system prefix and private query/tail tokens. Both are rounded down to whole temporal units; at 180 tokens per unit, the cache grows to 22 units' worth (3,960 tokens) then retains 17 units' worth (3,060 tokens), not necessarily 17 intact frames. The first pair's actual merged grid determines the effective thresholds and validates that they fit distinct groups. `cache_tokens` is inactive when both thresholds are present. `report()["compression"]` shows the effective trigger/target, most recent actual before/after counts, event count, grid, and the coordinate-aware TaR split.

Coordinate-aware mode is for native Qwen2.5-VL with a constant post-merge `H×W` grid. Each retained token carries its original temporal group ordinal and raster cell, independently per layer and KV head; the same gather selects the key, value and ID. Recent-query length is floored from current visual tokens divided by grid area, times `query_ratio`, with at least one group when TaR can afford it, capped by the whole-group TaR quota and the current group count minus one. For each matching cell, TaR ranks older tokens by negative mean cosine similarity to the resident tokens in those recent source groups. Resident recent tokens are protected; missing cells are not imputed. An older token with no matching recent cell, and any unused TaR capacity, are handled by the Value-norm selection. If the TaR allocation cannot cover one full group, the selector uses only Value norm.

### Adaptive VaN

[Algorithm 2](https://arxiv.org/html/2506.15745v2#A1) maps each layer's Value-norm coefficient of variation (CV) to a 2D average-pooling kernel. At each compression, compute FP32 L2 norms, then the population standard deviation divided by the mean over the layer's resident visual tokens and KV heads, before reserving any candidates. An all-zero layer has CV 0. The paper does not publish the model-specific thresholds. This port uses fixed, uncalibrated thresholds `0.25 / 0.50 / 0.75`, selecting kernels `7 / 5 / 3 / 1` from lowest to highest CV (equality selects the smaller kernel). This is separate from the upstream offline implementation's layer-index buckets.

Pool only within each original temporal group and KV head on its actual post-merge `H×W` grid. Average over resident cells in the centered window: both absent cells and out-of-grid padding are excluded from the denominator, but a resident zero contributes to the count. The workspace packs only occupied groups, at most 22 per tile regardless of source stream length. Pooling adjusts ranking scores only; already-reserved TaR/recent positions keep priority, ties favor earlier source IDs, and retained K/V tensors are gathered unchanged. `report()["compression"]["last_van_pooling"]` lists the applied CV and kernel per layer for the most recent event, or is `null` before any adaptive pooling event.

### Validation limits

Read-time position reindexing is not implemented. TaR scoring and attention both use cached keys already rotated at source MRoPE positions. The 4,096/3,072 interpretation, CV thresholds and 1 FPS protocol are explicit 3B adaptation choices, not a reproduction of the paper's 7B StreamingBench table. Query copies and workspaces are additional allocations beyond the visual cache. Report the backbone, port revision, effective budgets and actual sampling when comparing results.
