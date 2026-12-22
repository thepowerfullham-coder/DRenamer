"""Numerical bridge check, using only generated text and patterns (no test drawings)."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import paddle,onnx,onnxruntime as ort
from model_bridge import SHA,load_checked,get,W_NAME,B_NAME,digest
def sample(s,width,font):
    im=Image.new('L',(width,48),255)
    d=ImageDraw.Draw(im);d.text((5,22),s,font=font,fill=12,anchor='lm')
    arr=(np.array(im,dtype='float32')/127.5-1)
    return np.repeat(arr[None],3,0)
def texts(p,alpha):
    ids=p.argmax(-1)
    return [''.join(alpha[int(t)] for i,t in enumerate(row) if t!=0 and (i==0 or t!=row[i-1])).strip() for row in ids]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--font',type=Path,required=True);parser.add_argument('--candidate',type=Path);parser.add_argument('--report',type=Path)
    args=parser.parse_args();d=args.root;src=d/'baseline.onnx'; base,base_model,alpha=load_checked(src)
    m=onnx.load(args.candidate) if args.candidate else base_model
    weights={k:onnx.numpy_helper.to_array(get(m,n)).copy() for k,n in [('W',W_NAME),('b',B_NAME)]}
    if args.candidate:
        for n in (W_NAME,B_NAME): get(m,n).raw_data=get(base_model,n).raw_data
        assert m.SerializeToString()==base, 'candidate has changes outside W,b'
    orig=str(args.candidate or src)
    opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
    full=ort.InferenceSession(orig,sess_options=opt,providers=['CPUExecutionProvider'])
    enc=ort.InferenceSession(str(d/'encoder.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
    font=ImageFont.truetype(str(args.font),size=30);paddle.set_device('cpu')
    lin=paddle.nn.Linear(120,519);lin.weight.set_value(weights['W']);lin.bias.set_value(weights['b']);lin.eval()
    sizes=[(1,320),(2,320),(1,384),(1,511),(2,641),(1,1280)]
    samples=['КОРПУС 2','ПЭ.0711-25','Ø25±0,2','M12×1,5','Шпонка','Пример АБВ-95a','ФЛАНЕЦ 1-04','Отвод 45°'];i=0
    cases=[]
    for n,w in sizes:
        inputs=np.stack([sample(s,w,font) for s in samples[i:i+n]]);i+=n;feed={'x':inputs}
        full_y=full.run(None,feed)[0];f=enc.run(None,feed)[0]
        with paddle.no_grad(): pp=paddle.nn.functional.softmax(lin(paddle.to_tensor(f)),axis=-1).numpy()
        dec0=texts(full_y,alpha);dec1=texts(pp,alpha); md=float(np.abs(full_y-pp).max())
        assert np.isfinite(full_y).all() and np.isfinite(pp).all()
        assert md<5e-5 and (full_y.argmax(-1)==pp.argmax(-1)).all() and dec0==dec1
        cases.append(dict(n=n,width=w,time_steps=int(f.shape[1]),max_abs_probability_error=md,argmax_identical=True,ctc_text_identical=True,decoded=dec0))
    assert any(x['decoded'][0] for x in cases)
    report=dict(baseline_sha256=SHA,evaluated_sha256=digest(Path(orig).read_bytes()),onnx=onnx.__version__,ort=ort.__version__,paddle=paddle.__version__,provider='CPU',cases=cases,frames=sum(x['n']*x['time_steps'] for x in cases),max_abs_error=max(x['max_abs_probability_error'] for x in cases),scope='numerical equivalence of head inference on synthetic bitmaps, not recognition accuracy')
    if args.report: args.report.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
