# DRenamer: head-only continual-learning experiment

Research branch only, based on `b3ebb35710574117a06d3ad65b1229c364380861`. The application still ships the original 1.17.0 SHX model by default. This is not a release. The earlier GOST candidate was rejected; this experiment does **not** load or continue its weights.

[Русский отчёт: 1.17.0 и RKL@48 на тех же 50 PDF, свежие строки и статус фактического запуска](RESULTS-RU.md). The native A/B app comparison is pending: baseline A0 and Aeq controls are complete, but B1 did not begin analysis before the graphical session closed. Native regression tests (578/578 each on A0/Aeq/B) passed independently. Do not infer the real-PDF accuracy, speed, or timing delta of B from controls or head-only results.

## Final decision: do not promote

The single frozen contender improves overall isolated-line accuracy on the fresh blind proxy (546→569 of 784), but loses **two of 87 previously correct critical old designations**. Four others are recovered, so net 87→89 of 148 critical lines. Positive net is **not** a pass. The original 1.17.0 model remains the supported default. There was no second training/selection attempt after seeing blind or GUI results.

Fresh blind old CAD exact 158→163/224 (+7/−2), old general 201→209/240 (+8/−0), new hard technical 187→197/320 (+13/−3). Character edits 71→65, 70→59, 247→225, respectively. The previously exposed historical 96 GOST lines, reported separately, went 64→65 (+1/−0). See `run/final-heldout/` for the immutable model lock and pairwise aggregates; these are synthetic line results, not desktop app field accuracy. A separate real-GUI comparison tests exactly the same head, without tuning.

## Frozen candidate (research only)

* Selected **RKL@48** (2 of 12 trained checkpoints met all predeclared development gates); reconstructed ONNX SHA-256 `4d63ced6df8ee7e1ec1a50ec04706755c1a4f88d7c67a44f9ca86edf52db2606`.
* `weights/RKL-48.npz` contains only the two learned FP32 arrays, SHA-256 `419f4cf4deeef0b6ef8042951bf49243d16b55c4bbacf9b822015bc1ae9929e4`. The original ONNX at `src/DrawingRenamer.Core/Assets/ppocr` is deliberately unchanged. No hidden deployment or automatic fallback.
* Development new tech 146→156 correct /260 (edits 166→140); old CAD 179→183 /192 (15→9 edits); old general 167→173 /200 (53→43 edits). On all three development strata there were no previously correct lines lost by the selected checkpoint, including the 114/123 initially correct critical designations. These are selection scores, **not** application or blind results. Rehearsal labels covered 720 CAD + 720 general old-proxy rows; the frozen teacher was already exact on 669/720 and 620/720 respectively (these rows qualify for KD).
* 3,527 is the eligible training **pool**, not how many the selected checkpoint saw. Its 48 steps sampled 528 distinct fresh technical, 48 GOST, 288 old CAD and 288 old general rows (1,152 total, no repeats within a stratum). Of the 576 old exposures, 508 were teacher-correct and received KD; all 576 received supervised CTC. All four runs reached the fixed budget of 96; only the locked dev rule chose step 48.
* Independent raw-byte proof: 295/297 initializers untouched, only W/b move; every other serialized byte is unmodified. Identical argmax on 584 independent synthetic encoder-to-full-graph frames. `independent/METHODS.md` documents mathematical/numerical checks.
* Model licensing/notice: modified non-official DRenamer SHX classifier, based on the bundled [Paddle/RapidOCR Apache-2.0 model notice](../../docs/licenses/ppocr.txt); this experiment modifies W,b only. Data and font provenance are separately recorded in `data-recipe/RECIPE.md` and `data-recipe/NOTICES/`. No input dataset, original font files, benchmark PDF or private label is distributed here.

## Locked before fitting

`protocol.json` defines N (new supervised CTC), R (+supervised replay), RK (+KL distillation from the frozen source on teacher-correct replay), RKL (+L2-SP to the original head). Four matched schedules, 96 updates per arm, seed 19471. Exact domain sizes per step are 11 new engineering + 1 previously cleaned GOST, plus 6 CAD proxy + 6 general rows in replay arms. Only the original 120×519 classifier matrix and 519 biases can move. Blank ID 0, space 518; preprocessing, encoder parameters/buffers, dictionary and English recognizer do not change. The original model is eligible to win.

Selection uses only three fresh development strata. Literal Unicode is used before the app's `Trim`, Cyrillic preferences or designation parser. No gain in the new domain can offset loss of a baseline-correct critical designation on old development data. If **no** trained checkpoint meets every development gate, A0 is the official dev winner and exactly one predeclared diagnostic challenger may be evaluated; it must not be released as a proven improvement. No second choice after independent holdout or application evaluation.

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

### Reproduce the exact comparison package

On a machine with this branch checked out and Python dependencies installed:

```bash
# Run inside tools/continual-ocr. The target directory must be new and outside the source checkout.
mkdir -p work
python model_bridge.py patch --source ../../src/DrawingRenamer.Core/Assets/ppocr/eslav_PP-OCRv5_rec_mobile.onnx --head weights/RKL-48.npz --out work/RKL-48.onnx
python stage_candidate.py --copy-from ../.. --checkout /path/to/NEW_disposable_B --candidate work/RKL-48.onnx --decision run/selected-before-test.json --patch-core --install-model
# Aeq control: repeat with a SECOND NEW directory and omit --install-model. Compile Core in each or overlay only B in an identical Aeq runtime after hash verification.
```

A writable production checkout, Git worktree, existing folder or moved/relinked staging directory is not an allowed write target. Only a disposable `git archive` export of the exact base commit is marked. The staging helper refuses hashes other than the independently reviewed fixed challenger. A0 remains the official unchanged package, Aeq the comparison Core + original eslav, B the same Core + exact research head. For a method reproduction, rebuild the frozen dataset from the separate `data-recipe` instructions (set `DR_BASE_ONNX` to the clean SHX source); confirm immutable input digests before `experiment.py`. Adam uses no weight decay. Re-running is for reproducibility, not for modifying the chosen model on the basis of final tests.
