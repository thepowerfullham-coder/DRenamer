# Synthetic equal-width GPU lab (benchmark only)

This mode belongs to the existing DRenamer benchmark. It never accepts PDFs, changes runtime preferences, or modifies the production OCR path. Inputs are eight different fabricated digit rows, not engineering drawings; per-row NCHW values, padding, size and order are identical at batch sizes 1/4/8. No third-party model is loaded. It reads the two bundled PP-OCRv5 recognizers; their converted ONNX bytes are identified by SHA-256.

On Windows x64, from the checkout:

```powershell
dotnet build .\tools\DrawingRenamer.OcrBenchmark\DrawingRenamer.OcrBenchmark.csproj -c Release -r win-x64
$exe = '.\tools\DrawingRenamer.OcrBenchmark\bin\Release\net10.0\win-x64\DrawingRenamer.OcrBenchmark.exe'
& $exe --list
& $exe --shape-lab --describe
& $exe --shape-lab --cpu
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\DrawingRenamer.OcrBenchmark\Run-ShapeLab.ps1 -Adapter 'NVIDIA GeForce GTX 1650'
```

The last command runs both the equal-width batch sweep and the separate specialization/profile probe. Pass -BenchmarkExe for a staged executable and -OutputDirectory for the existing Drive AdaptiveOCR/Logs directory. The dedicated script needs no administrator privileges or account logins and captures only allowlisted aggregate timing/placement, hashes, any NVIDIA-reported memory capacity if available, and exit status. Missing or ambiguous adapters, numerical/decoding parity failures and unavailable DML placement produce a nonzero exit; an unknown VRAM size is explicitly marked unverified. No benchmark or model is downloaded at measurement time.

## Interpret the results

- The batch sweep uses ORT (like the current core: two CPU threads, sequential DML Run, memory-pattern optimization off for DML), fixed eight-row work, one discarded warm round, and five timed rounds in rotating order. Medians and nearest-rank p95 are **per 8 rows**, not per PDF. With five measured rounds p95 is the slowest round, not a population tail estimate. These are exploratory forward-pass timings; status, manual edits, CER, and extraction quality on drawings must be tested separately on paired labeled data.
- The lab compares each decoded CTC token sequence and mean-confidence threshold side (.35/.65/.75/.80/.92/.97) with the CPU singleton reference and reports maximum drift. These synthetic checks cannot guarantee identical application decisions. The peak reported by the batch tool is the cumulative **process** peak working set, not incremental memory or GPU VRAM.
- The trace probe runs only on East-Slavic width 320, batch 1. It compares normal DML with an ORT session bound by name to the model's N and W; no ONNX model, crop, pixel or tensor is changed. Timed runs and observation of ORT node assignments use **separate** sessions. The probe must find an actual DML kernel event in both traces and enforce CPU reference parity; temporary synthetic-only profiling files are discarded. Provider event counts reflect graph partitioning/fusion, not GPU hardware occupancy, transfer time, FLOPs, or utilization. The regular batch sweep reports requested provider; per-node placement for all model/width combinations is not certified.
- Session init time is not included in warm Run times, and session creation does not measure application cold launch. CPU-only runs report a reference; they cannot validate a GPU. ORT DML does not support concurrent Run calls on the same session, so collecting identical widths across logically dependent OCR retries is **not** a free throughput gain. Random late-arriving rows should not be resized, padded differently, delayed indefinitely, or reordered to fill a batch. Fewer raw calls on fake rows alone is not a reason to change normal OCR.
- For reproducibility run with other heavy workloads stopped, compare the same runtime/model hashes, repeat across fresh processes and reverse order for a decision. Confirm real designation **and** name, sheet/rotation, review status, cold p50/p95, real warm throughput, memory headroom and cancellation before enabling any optimization.

Original work-PC baseline on the unmodified GPU branch at 4cc3069: 2 eligible of 5 PDFs, 93 calls (80 width 320); 3.474 s warm CPU and 8.784 s warm GTX 1650 DirectML. Baseline parity covered designation/name candidate strings only. OnnxRun wall times were about 2.310 s and 7.619 s: this includes data transfers, waiting and possible CPU-assigned nodes and does not isolate a kernel or copy. No current GTX capacity, new GTX trial, RTX 3060 Ti trial or NVIDIA driver update are implied.

References: [DirectML configuration and fixed shapes](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html#performance-tuning), [CUDA EP requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements). CUDA/cuDNN is not part of this test or a requirement for users. Adding a different runtime would require separate deployment, hardware, correctness and end-to-end testing.