# DRenamer: head-only continual-learning experiment

Research branch only, based on `b3ebb35710574117a06d3ad65b1229c364380861`. The application still ships the original 1.17.0 SHX model by default. This is not a release. The earlier GOST candidate was rejected; this experiment does **not** load or continue its weights.

## Locked before fitting

`protocol.json` defines N (new supervised CTC), R (+supervised replay), RK (+KL distillation from the frozen source on teacher-correct replay), RKL (+L2-SP to the original head). Four matched schedules, 96 updates per arm, seed 19471. Exact domain sizes per step are 11 new engineering + 1 previously cleaned GOST, plus 6 CAD proxy + 6 general rows in replay arms. Only the original 120×519 classifier matrix and 519 biases can move. Blank ID 0, space 518; preprocessing, encoder parameters/buffers, dictionary and English recognizer do not change. The original model is eligible to win.

Selection uses only three fresh development strata. Literal Unicode is used before the app's `Trim`, Cyrillic preferences or designation parser. No gain in the new domain can offset loss of a baseline-correct critical designation on old development data. If a trained checkpoint does not meet every gate, A0 is the official dev winner and exactly one predeclared diagnostic challenger may be evaluated; it must not be released as a proven improvement. No second choice after independent holdout or application evaluation.

## Reproduction (Python 3.12; CPU)

Install `requirements.txt` in an isolated venv. From `tools/continual-ocr`:

```bash
BASE=../../src/DrawingRenamer.Core/Assets/ppocr/eslav_PP-OCRv5_rec_mobile.onnx
python model_bridge.py extract --source "$BASE" --out work/bridge
python verify_bridge.py --root work/bridge --font /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf --report work/Aeq.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python test_contracts.py
python independent/audit_losses.py .
python experiment.py --bridge work/bridge --splits /path/to/frozen/splits --cache work/features --out work/preflight --prepare-only
PREFLIGHT=$(sha256sum work/preflight/preflight.json | cut -d' ' -f1)
python experiment.py --bridge work/bridge --splits /path/to/frozen/splits --cache work/features --out work/result --expected-preflight "$PREFLIGHT"
```

The fitting entry point reads only named training/development TSVs. `*_train.tsv` and `*_dev.tsv` contain line-image path, TAB and literal transcription; `old_cad_designations_dev.tsv` is a pre-tagged subset of `old_cad_dev.tsv`. An external custodian isolates the independent final samples. `preflight.json` records content-based fingerprints including features, critical flags and schedule identities before gradients. It does not publish private paths or training examples. The earlier exposed HF 96 and the unchanged local drawing benchmark are **not** selection data. The old CAD/general data are a licensed, synthetic retention proxy, not the original SHX training corpus. Development counts do not measure app-level drawing accuracy.

For a frozen research B, `model_bridge.py patch --source "$BASE" --head <chosen-head.npz> --out <new.onnx>` reconstructs the exact file; restoring W0,b0 must restore the original graph bytes. Independently validate the bytes and output, then run `stage_candidate.py` in disposable, explicit candidate copies only. Never run this script on an active installation; for Aeq use `--patch-core` only, and for B add `--install-model`. The resulting Core accepts only exact SHA/size for known models, never arbitrary user-supplied ONNX. Runtime and A/B paths must be verified by hash after dotnet build (assets use `PreserveNewest`). The measured desktop UI, not head-only timing, determines application speed.
