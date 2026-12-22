"""Make ONLY a separate, checksum-verified research checkout accept both A and frozen B.
Use --patch-core for Aeq/B; use --install-model only in a separate B checkout or
use the checked full ONNX overlay after a build, never overwrite a release path.
"""
from pathlib import Path
import argparse,hashlib,json,io,subprocess,zipfile
SOURCE="b3ebb35710574117a06d3ad65b1229c364380861"
MARKER=".continual-ocr-disposable.json"
BASE='6fd784e3f57ca6876795a2f3b20d04da41ffbf72b8aaed18ddb8e3e24ea7d5c1'
APPROVED_B='4d63ced6df8ee7e1ec1a50ec04706755c1a4f88d7c67a44f9ca86edf52db2606'
EN='c3461add59bb4323ecba96a492ab75e06dda42467c9e3d0c18db5d1d21924be8'
ORIG='''        return sha256 is not null && bytes.Length == size &&
            Convert.ToHexString(SHA256.HashData(bytes)) == sha256;'''
TEMPLATE='''        if (sha256 is null || bytes.Length != size) return false;
        var actual = Convert.ToHexString(SHA256.HashData(bytes));
        return actual == sha256 || (language == "eslav" && actual == "{sha}");'''

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def isolate(src,dest,expected):
    """Export only pinned tracked files to an entirely new, separate directory."""
    src=src.resolve(strict=True); dest=dest.resolve()
    if dest.exists() or dest==src or dest.is_relative_to(src):raise ValueError('destination must be a NEW directory outside the source checkout')
    blob=subprocess.check_output(['git','-C',str(src),'archive','--format=zip',SOURCE]); ar=zipfile.ZipFile(io.BytesIO(blob))
    for i in ar.infolist():
        path=dest/i.filename
        if path.resolve()==dest or not path.resolve().is_relative_to(dest) or ((i.external_attr>>16)&0o170000)==0o120000:raise ValueError('unsafe archive entry')
    dest.mkdir(parents=True,exist_ok=False);ar.extractall(dest)
    (dest/MARKER).write_text(json.dumps({'base':SOURCE,'root':str(dest),'B':expected}),encoding='utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkout',type=Path,required=True);p.add_argument('--copy-from',type=Path,help='initialise a NEW disposable export from a local Git repository containing the original commit');p.add_argument('--candidate',type=Path,required=True);p.add_argument('--decision',type=Path,required=True);p.add_argument('--patch-core',action='store_true');p.add_argument('--install-model',action='store_true');a=p.parse_args()
    model=a.checkout/'src'/'DrawingRenamer.Core'/'Assets'/'ppocr';es=model/'eslav_PP-OCRv5_rec_mobile.onnx';en=model/'en_PP-OCRv5_rec_mobile.onnx';core=a.checkout/'src'/'DrawingRenamer.Core'/'PpOcrReader.cs'
    expected=json.loads(a.decision.read_text(encoding='utf-8'))['candidate_sha256']
    if expected!=APPROVED_B or expected==BASE or sha(a.candidate)!=expected or a.candidate.stat().st_size!=7911802:raise ValueError('not the selected artifact')
    if a.copy_from:isolate(a.copy_from,a.checkout,expected)
    dest=a.checkout.resolve(strict=True); marker=dest/MARKER
    if not marker.is_file() or marker.is_symlink() or (dest/'.git').exists() or json.loads(marker.read_text(encoding='utf-8'))!={'base':SOURCE,'root':str(dest),'B':expected}:raise ValueError('not the isolated research export; refusing to edit. Use --copy-from <repo> --checkout <new-outside-dir>')
    for file in (es,en,core):
        if file.resolve()!=dest/file.relative_to(a.checkout) or file.stat().st_nlink>1:raise ValueError('linked input in disposable export; no write')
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
