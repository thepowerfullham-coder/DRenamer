"""Verify the exact SHX-to-GOST head change before pinning it in DRenamer.

Only an experimental Russian ONNX is inspected. No user PDFs or training
samples are needed. Python packages: numpy, onnx and onnxruntime==1.24.4.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as rt

BASE_SHA = "6fd784e3f57ca6876795a2f3b20d04da41ffbf72b8aaed18ddb8e3e24ea7d5c1"
PERMITTED = {"linear_8.w_0": (120, 519), "linear_8.b_0": (519,)}
MAX_CONF = 1.0 + 1.0 / (1 << 22)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(base_path, candidate_path, expected_sha):
    base_bytes = base_path.read_bytes()
    cand_bytes = candidate_path.read_bytes()
    if digest(base_bytes) != BASE_SHA:
        raise ValueError("Not the exact eslav ONNX of b3ebb35.")
    if digest(cand_bytes) != expected_sha.lower() or cand_bytes == base_bytes:
        raise ValueError("Candidate digest mismatch, or unchanged model.")
    base = onnx.load_model_from_string(base_bytes)
    cand = onnx.load_model_from_string(cand_bytes)
    before = {t.name: t for t in base.graph.initializer}
    after = {t.name: t for t in cand.graph.initializer}
    if set(before) != set(after):
        raise ValueError("Initializer set changed")
    changes = {}
    for name, dims in PERMITTED.items():
        t, orig = after[name], before[name]
        if (tuple(t.dims) != dims or t.data_type != onnx.TensorProto.FLOAT
                or len(t.raw_data) != int(np.prod(dims)) * 4 or orig.raw_data == t.raw_data):
            raise ValueError(f"Unexpected head tensor: {name}")
        w = np.frombuffer(t.raw_data, dtype="<f4")
        ref = np.frombuffer(orig.raw_data, dtype="<f4")
        if not np.isfinite(w).all():
            raise ValueError("Non-finite candidate weights")
        changes[name] = dict(changed_elements=int(np.count_nonzero(w != ref)),
                             max_abs_delta=float(np.max(np.abs(w - ref))),
                             dimensions=list(dims))
        # Restore ONLY the raw data. Everything else must match, even metadata.
        t.raw_data = orig.raw_data
    if cand.SerializeToString(deterministic=True) != base.SerializeToString(deterministic=True):
        raise ValueError("Candidate changes something other than the two authorized raw_data fields")
    cand = onnx.load_model_from_string(cand_bytes)
    onnx.checker.check_model(cand)
    options = rt.SessionOptions()
    options.intra_op_num_threads = 2
    sess = rt.InferenceSession(cand_bytes, sess_options=options, providers=["CPUExecutionProvider"])
    alphabet = sess.get_modelmeta().custom_metadata_map["character"].rstrip("\r\n").split("\n")
    classes = len(alphabet) + 2
    if classes != 519 or len(sess.get_inputs()) != 1 or len(sess.get_outputs()) != 1:
        raise ValueError("Incompatible input/output/alphabet")
    rng = np.random.default_rng(20261222)
    checks = []
    for width in (320, 321, 384, 640, 1279, 1280):
        for kind in ("white", "black", "noise"):
            shape = (1, 3, 48, width)
            x = (np.full(shape, 1 if kind == "white" else -1, dtype=np.float32)
                 if kind != "noise" else rng.uniform(-1, 1, shape).astype(np.float32))
            y, = sess.run(None, {sess.get_inputs()[0].name: x})
            if (y.ndim != 3 or y.shape[0] != 1 or y.shape[1] == 0 or y.shape[2] != classes
                    or y.dtype != np.float32 or not np.isfinite(y).all() or y.min() < 0
                    or y.max() > MAX_CONF):
                raise ValueError(f"Invalid Softmax output on {kind} W={width}")
            max_sum_error = float(np.max(np.abs(y.sum(axis=-1, dtype=np.float64) - 1)))
            if max_sum_error > 2e-5:
                raise ValueError("Output is not normalized")
            checks.append(dict(width=width, pattern=kind, steps=int(y.shape[1]),
                               max_probability=float(y.max()), max_sum_error=max_sum_error))
    return dict(model_sha256=digest(cand_bytes), model_bytes=len(cand_bytes),
                base_sha256=BASE_SHA, graph_equal_except=list(PERMITTED),
                tensors=len(before), changes=changes, classes=classes, onnxruntime=rt.__version__,
                inference_providers=sess.get_providers(), output_checks=checks,
                note="Same Softmax graph and pinned CPU provider; probes are smoke tests, not accuracy metrics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--candidate-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = validate(args.base, args.candidate, args.candidate_sha256)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"PASS {out['tensors']} tensors; {len(out['output_checks'])} native CPU probes; SHA256 {out['model_sha256']}")