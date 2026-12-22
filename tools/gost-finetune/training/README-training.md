# DRenamer GOST CTC fine-tuning experiment

Base source: [DRenamer b3ebb357](https://github.com/thepowerfullham-coder/DRenamer/commit/b3ebb35710574117a06d3ad65b1229c364380861). The 1.17.0-preview.1 tag has the same OCR logic. Only the exact existing SHX eslav classifier was fine-tuned, not the English recognizer, crop or layout logic. This is a new, non-official model derived from the bundled ONNX, not a Paddle-maintained checkpoint. Keep the base model for rollback. See the app comparison separately.

**Source data:** [Mkz-Prog/gost-ru-technical-ocr-dataset](https://huggingface.co/datasets/Mkz-Prog/gost-ru-technical-ocr-dataset/tree/099292eae636fad86ae7b7c8a87771e78fd22867). Revision 099292eae636fad86ae7b7c8a87771e78fd22867, declared MIT in the original dataset card. No source font or images are redistributed. Underlying PP-OCRv5 model: Apache 2.0, © PaddlePaddle Authors, converted to ONNX by RapidOCR, subsequently adapted by DRenamer. This experiment modifies only the CTC classifier. See docs/licenses/ppocr.txt in DRenamer; the license text is retained.

**Split and fit:** Original 1,000 labeled JPEGs, 234 distinct texts. Exact characters (including script), training/validation/test families fixed before training. No underlying family shared across splits. Train 802; 12 images excluded after independent visual QA for unsupported font glyphs, then 22 additional images where encoded label+repeat count cannot fit the time steps after production preprocessing. 768 images contribute gradients. No real drawing, private OCR outcome or filename was an input to fitting or model selection. No changes whatsoever to the validation (102) or test (96) sets. They measure isolated synthetic line images, not end-to-end recognition on real PDFs.

The recognition crop mimics C# ReadLine on a labeled single-line ROI; 48 px height, app margin, BGR normalized to [-1,1], zero padding right to width 320 minimum; input cap 1280. Frozen encoder outputs are cached losslessly as FP32. Inputs with unrepresentable CTC lengths are excluded only for gradient updates, not from either evaluation. Official PaddlePaddle CTC integrates softmax, so pass raw, unscaled logits (time,batch,519), blank=0. Optimize the existing affine head with Adam, original-logit KL anchor, exact class mask for eligible training characters only. Weights and bias for all other classes remain bit-identical. Seeds and hyperparameters in config.json. The best **trained** epoch among 24 is selected by fewest absolute validation edit operations, most exact lines, then earliest epoch; this does not assert an improvement over baseline. Only after saving the selected model and SHA does final evaluation open test labels and run full ONNX for both models. CER is edits/reference Unicode code points; exact match is literal, without folding Cyrillic into Latin or vice versa. Parsers, heuristics and runtime timing require the separate native-app test.

## Reproduce from a fresh directory, Linux CPU, Python 3.12

Copy the scripts into one directory as in this bundle, set BASE to an existing checkout of DRenamer at the base SHA. Download the pinned public dataset (its images must be materialized, not LFS pointers). Substitute the original dataset source directory for DATA. No user PDFs or production artifacts are required.

~~~sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python bridge/model_bridge.py extract --source "$BASE/src/DrawingRenamer.Core/Assets/ppocr/eslav_PP-OCRv5_rec_mobile.onnx" --out bridge
python -c "import json;from pathlib import Path;p=Path('bridge/alphabet.json');Path('allowed_chars.txt').write_text('\n'.join(json.loads(p.read_text(encoding='utf-8'))[1:]), encoding='utf-8')"
python dataset/prepare_dataset.py --root "$DATA" --out splits --vocab allowed_chars.txt
python features.py --images "$DATA/ocr_dataset" --bridge bridge --out features
python train_head.py --bridge bridge --splits splits --features features --out reproduced
python bridge/verify_bridge.py --root bridge --font /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf --candidate reproduced/candidate.onnx --report reproduced/parity.json
~~~

Compare reports by source commit, source CSV, grouping and file+SHA+label hashes in audit.json, model hashes and metrics. Absolute TSV path hashes depend on the local mount path. Floating-point kernels can vary by machine/library. Do not select or retrain based on the 50-PDF benchmark without defining a new blind real-document holdout.

## Recorded synthetic results
Bounded domain: 96 test images but only 22 unique literal test strings because several renders repeat each phrase. No complete test string appeared as a training phrase or as a whole-word substring of one. One eligible *training* example contained the validation part number as a substring inside a longer sentence; that weakness affects interpretation of validation, not the held-out test. Do not equate read-back parity with perfect OCR.

Selected epoch 17. Synthetic test: exact 64/96 → 67/96 (4 newly correct, 1 regression); raw Unicode character edits 155 → 122 of 1,366 (CER 11.35% → 8.93%). Validation: exact 70/102 → 75/102; edits 122 → 87 of 1,240 (CER 9.84% → 7.02%). 16,698 of 62,799 head scalars changed (= 138 seen classes including blank × [120 weights + 1 bias]); everything else remains identical. Three CTC-infeasible lines each in val/test are included in these scores. No assurance of an increase on real documents or faster runtime is implied. See measured application comparison separately.
