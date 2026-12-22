"""Reproduce the b3ebb35 DRenamer line recognizer's single-line ROI and tensor.
No language rewrite or label conditioning. Public synthetic line images only.
"""
import argparse,json,math,hashlib,time
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort

def tensor(path):
    with Image.open(path) as im: a=np.asarray(im.convert('RGB'))[:,:,::-1].copy()
    h,w=a.shape[:2]; dark=a.sum(axis=2)<660
    counts=dark.sum(axis=1); good=(counts>=max(2,w//140)) & (counts<w*.85)
    ys=np.flatnonzero(good)
    # Independent labeled lines are supplied as a single ROI (the app's single-line mode).
    if len(ys)<1 or ys[-1]-ys[0]<2: raise ValueError(f'no valid foreground rows: {path.name}')
    top,bottom=int(ys[0]),int(ys[-1])+1
    xs=np.flatnonzero(dark[top:bottom][counts[top:bottom]<w*.85].any(axis=0))
    if not len(xs): raise ValueError(f'no valid ink: {path.name}')
    left,right=int(xs[0]),int(xs[-1])+1
    margin=max(1,(bottom-top)//6); scale=(bottom-top+2*margin)/48.
    resized_width=max(1,min(1280,math.ceil((right-left+2*margin)/scale)))
    scalex=max(scale,(right-left+2*margin)/resized_width)
    sx=left-margin+(np.arange(resized_width)+.5)*scalex-.5
    sy=top-margin+(np.arange(48)+.5)*scale-.5
    ix=np.floor(sx).astype(np.int32); iy=np.floor(sy).astype(np.int32)
    fx=(sx-ix).astype(np.float32)[None,:,None]; fy=(sy-iy).astype(np.float32)[:,None,None]
    # Sample constant white outside source, as in ReadLine.Sample.
    def sample(x,y):
        v=a[np.clip(y,0,h-1)[:,None],np.clip(x,0,w-1)[None,:]].astype(np.float32)
        v[(y<0)|(y>=h),:]=255.; v[:,(x<0)|(x>=w)]=255.
        return v
    t=sample(ix,iy)*(1-fx)+sample(ix+1,iy)*fx
    b=sample(ix,iy+1)*(1-fx)+sample(ix+1,iy+1)*fx
    normalized=(t*(1-fy)+b*fy)/np.float32(127.5)-np.float32(1)
    out=np.zeros((1,3,48,max(320,resized_width)),np.float32)
    out[0,:,:,:resized_width]=normalized.transpose(2,0,1)
    return out

def session(model):
    opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
    return ort.InferenceSession(str(model),opt,providers=['CPUExecutionProvider'])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    q=argparse.ArgumentParser();q.add_argument('--images',type=Path,required=True);q.add_argument('--bridge',type=Path,required=True);q.add_argument('--out',type=Path,required=True);a=q.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    s=session(a.bridge/'encoder.onnx');name=s.get_inputs()[0].name
    manifest={'encoder_sha256':sha(a.bridge/'encoder.onnx'),'files':[],'rejected':[]}
    files=sorted(p for p in a.images.rglob('*') if p.suffix.lower() in {'.png','.jpg','.jpeg'})
    if not files or len(files)!=len(set(p.name for p in files)):raise ValueError('no images or nonunique image basenames')
    start=time.monotonic()
    for i,p in enumerate(files):
        try:t=tensor(p)
        except ValueError as ex:manifest['rejected'].append({'file':p.name,'reason':str(ex)});continue
        f=s.run(None,{name:t})[0][0]
        if f.ndim!=2 or f.shape[1]!=120 or not np.isfinite(f).all():raise ValueError('bad encoder output')
        np.save(a.out/(p.name+'.npy'),f)
        manifest['files'].append({'file':p.name,'image_sha256':sha(p),'width':t.shape[-1],'T':f.shape[0]})
        if (i+1)%200==0:print(f'features {i+1}/{len(files)} in {time.monotonic()-start:.1f}s',flush=True)
    (a.out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{len(manifest["files"])} feature records, {len(manifest["rejected"])} rejected',flush=True)
if __name__=='__main__':main()
