"""Create an isolated UI candidate from the exact published control ZIP.

Build DrawingRenamer.Core in Release after applying ONLY the reviewed ONNX
pins at the experimental commit. The installer will never update an existing
directory. All comparisons are relative to unmodified v1.17.0-preview.1.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

RELEASE_SHA = "37dac229b4d89a47e27dc64c8340ae7f72b914c0c7198384ca70663f78176db5"
BASE_ONNX_SHA = "6fd784e3f57ca6876795a2f3b20d04da41ffbf72b8aaed18ddb8e3e24ea7d5c1"
MODEL_ENTRY = "ppocr/eslav_PP-OCRv5_rec_mobile.onnx"


def sha_stream(file):
    return hashlib.file_digest(file, "sha256").hexdigest()


def sha_path(file):
    with file.open("rb") as stream:
        return sha_stream(stream)


def build(release, contract, onnx_path, core_dir, destination, manifest):
    if sha_path(release) != RELEASE_SHA:
        raise ValueError("Wrong baseline ZIP.")
    if destination.exists() or manifest.exists() or destination.resolve() in manifest.resolve().parents:
        raise ValueError("Use a NEW isolated folder plus a NEW manifest outside that folder.")
    report = json.loads(contract.read_text(encoding="utf-8-sig"))
    candidate = sha_path(onnx_path)
    if (candidate == BASE_ONNX_SHA or report["model_sha256"] != candidate
            or report["base_sha256"] != BASE_ONNX_SHA or report["classes"] != 519
            or len(report["output_checks"]) != 18 or report["onnxruntime"] != "1.24.4"):
        raise ValueError("Wrong candidate or missing contract checks.")
    with zipfile.ZipFile(release) as control:
        files = [e for e in control.infolist() if not e.is_dir()]
        names = {PurePosixPath(e.filename.replace("\\", "/")).as_posix() for e in files}
        replacements = {MODEL_ENTRY: onnx_path, "DrawingRenamer.Core.dll": core_dir / "DrawingRenamer.Core.dll"}
        if "DrawingRenamer.Core.pdb" in names:
            replacements["DrawingRenamer.Core.pdb"] = core_dir / "DrawingRenamer.Core.pdb"
        for name, source in replacements.items():
            if name not in names or not source.is_file():
                raise FileNotFoundError(f"Missing replacement {name}.")
        if len(names) != len(files):
            raise ValueError("Duplicate baseline path.")
        destination.mkdir(parents=True, exist_ok=False)
        changed = {}
        for file in files:
            name = PurePosixPath(file.filename.replace("\\", "/")).as_posix()
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts or ":" in name:
                raise ValueError(f"Unsafe baseline entry {name}.")
            path = destination.joinpath(*rel.parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            with control.open(file) as s:
                if name in replacements:
                    old = sha_stream(s)
                    shutil.copyfile(replacements[name], path)
                    new = sha_path(path)
                    if new == old or (name == MODEL_ENTRY and old != BASE_ONNX_SHA):
                        raise ValueError(f"Wrong replacement {name}.")
                    changed[name] = {"baseline": old, "candidate": new}
                else:
                    with path.open("xb") as f:
                        shutil.copyfileobj(s, f)
        # Re-read EVERY non-replaced file against the original ZIP; do not
        # count the installed model/DLL as evidence of equal process settings.
        same = 0
        for file in files:
            name = PurePosixPath(file.filename.replace("\\", "/")).as_posix()
            with control.open(file) as f:
                exp = changed[name]["candidate"] if name in changed else sha_stream(f)
            if sha_path(destination / name) != exp:
                raise ValueError(f"Package verification failed: {name}.")
            same += int(name not in changed)
        if {p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()} != names:
            raise ValueError("Unexpected files in package.")
    payload = {"release_tag":"v1.17.0-preview.1","release_zip_sha256":RELEASE_SHA,"unchanged_files":same,
               "changed_files":changed,"total_files":len(names),"onnx_contract_sha256":sha_path(contract),
               "model_sha256":candidate, "ui":"same WinUI binary as published release"}
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"PASS: {same} unchanged, {len(changed)} explicitly replaced.")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["release", "contract", "onnx", "core", "destination", "manifest"]:
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    build(a.release, a.contract, a.onnx, a.core, a.destination, a.manifest)