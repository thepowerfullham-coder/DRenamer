"""Make ONLY a separate, checksum-verified research checkout accept both A and frozen B.
Use --patch-core for Aeq/B; use --install-model only in a separate B checkout or
use the checked full ONNX overlay after a build, never overwrite a release path.
"""
from pathlib import Path
import argparse,hashlib,json
BASE='6fd784e3f57ca6876795a2f3b20d04da41ffbf72b8aaed18ddb8e3e24ea7d5c1'
EN='c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8'
ORIG='''        return sha256 is not null && bytes.Length == size &&
            Convert.ToHexString(SHA256.HashData(bytes)) == sha256;'''
TEMPLATE='''        if (sha256 is null || bytes.Length != size) return false;
        var actual = Convert.ToHexString(SHA256.HashData(bytes));
        return actual == sha256 || (language == "eslav" && actual == "{sha}");'''

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkout',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--decision',type=Path,required=True);p.add_argument('--patch-core',action='store_true');p.add_argument('--install-model',action='store_true');a=p.parse_args()
    model=a.checkout/'src'/'DrawingRenamer.Core'/'Assets'/'ppocr';es=model/'eslav_PP-OCRv5_rec_mobile.onnx';en=model/'en_PP-OCRv5_rec_mobile.onnx';core=a.checkout/'src'/'DrawingRenamer.Core'/'PpOcrReader.cs'
    expected=json.loads(a.decision.read_text(encoding='utf-8'))['candidate_sha256']
    if len(expected)!=64 or expected==BASE or sha(a.candidate)!=expected or a.candidate.stat().st_size!=7911802:raise ValueError('not the selected artifact')
    # The decision itself must come from the trusted branch/handoff. A hash is NOT a confidence proof.
    if sha(en)!=EN or sha(es) not in (BASE,expected):raise ValueError('not the clean supported checkout')
    code=core.read_bytes(); nl=b'\r\n' if b'\r\n' in code else b'\n'; orig=ORIG.encode().replace(b'\n',nl);new=TEMPLATE.format(sha=expected.upper()).encode().replace(b'\n',nl)
    if a.patch_core:
        if code.count(orig)==1:core.write_bytes(code.replace(orig,new));code=core.read_bytes()
        elif code.count(new)!=1:raise ValueError('unexpected IsReleasedModel implementation; no change')
    if a.install_model:
        if code.count(new)!=1: raise ValueError('patch exact research allowlist first')
        if a.candidate.resolve()==es.resolve():raise ValueError('use separate candidate artifact')
        if sha(es)==BASE: es.write_bytes(a.candidate.read_bytes())
        if sha(es)!=expected:raise ValueError('staged model mismatch')
    print(json.dumps({'staged_model_sha256':sha(es),'EN_sha256':sha(en),'research_pin_present':code.count(new)==1,'source_sha256':sha(core)}))
if __name__=='__main__':main()
