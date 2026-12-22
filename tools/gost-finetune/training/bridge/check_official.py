"""Audit whether the original PaddleOCR pretraining snapshot can act as a training-state base.
Not used for the head-only training/ONNX. Never open an arbitrary pickle.
"""
import argparse,hashlib,sys,pickle
from pathlib import Path
import numpy as np
from model_bridge import SHA,load_checked,get,W_NAME,B_NAME,digest
CKSHA='7960917674b33127072d56e5f3e3bc9f4f819f36538d5deedeca212c96b3f45c'
class SafeArrayPickle(pickle.Unpickler):
    def find_class(self,module,name):
        if module in ('numpy.core.multiarray','numpy._core.multiarray') and name=='_reconstruct':
            return np._core.multiarray._reconstruct
        if module=='numpy' and name in ('ndarray','dtype'):return getattr(np,name)
        raise ValueError(f'not an expected checkpoint class: {module},{name}')
def main():
    import yaml,json,onnx,paddle,onnxruntime as ort
    from PIL import ImageFont
    from verify_bridge import sample,texts
    from ppocr.modeling.backbones.rec_lcnetv3 import PPLCNetV3
    from ppocr.modeling.heads.rec_multi_head import MultiHead
    ck=Path('official_eslav.pdparams')
    assert digest(ck.read_bytes())==CKSHA
    with ck.open('rb') as f:sd=SafeArrayPickle(f).load()
    del sd['StructuredToParameterName@@']
    cfg=yaml.safe_load(Path('PaddleOCR/configs/rec/PP-OCRv5/multi_language/eslav_PP-OCRv5_mobile_rec.yml').read_text())['Architecture']
    cfg2=cfg['Head']
    ctckey='head.ctc_head.fc.';nrkey='head.gtc_head.tgt_word_prj.weight'
    _,m,alpha=load_checked('baseline.onnx')
    assert sd[ctckey+'weight'].shape==(120,519) and sd[ctckey+'bias'].shape==(519,)
    net=paddle.nn.Layer();net.backbone=PPLCNetV3(**cfg['Backbone'])
    # Official NRTR constructs one further class, see rec_nrtr_head.py, __init__.
    nr_classes=sd[nrkey].shape[-1]
    net.head=MultiHead(net.backbone.out_channels,{'CTCLabelDecode':519,'NRTRLabelDecode':nr_classes-1},**cfg2)
    state=net.state_dict(); mismatch=[(k,v.shape,sd.get(k,np.empty(0)).shape) for k,v in state.items() if k not in sd or list(v.shape)!=list(sd[k].shape)]
    print('NRTR requested', nr_classes-1,'raw shape',sd[nrkey].shape,'keys',len(sd),len(state),'missing',list(set(sd)^set(state))[:5],'mismatch',mismatch[:15],flush=True)
    assert set(sd)==set(state) and not mismatch
    sw=onnx.numpy_helper.to_array(get(m,W_NAME));sb=onnx.numpy_helper.to_array(get(m,B_NAME))
    official_head_equal=dict(W=np.array_equal(sw,sd[ctckey+'weight']),b=np.array_equal(sb,sd[ctckey+'bias']))
    sd[ctckey+'weight']=sw.copy(); sd[ctckey+'bias']=sb.copy()
    net.set_state_dict(sd);net.eval()
    opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.inter_op_num_threads=1
    full=ort.InferenceSession('baseline.onnx',sess_options=opt,providers=['CPUExecutionProvider'])
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size=30)
    sizes=[(1,320),(2,320),(1,384),(1,511),(2,641),(1,1280)]
    samples=['КОРПУС 2','ПЭ.0711-25','Ø25±0,2','M12×1,5','Шпонка','Пример АБВ-95a','ФЛАНЕЦ 1-04','Отвод 45°']
    report=dict(checkpoint_sha256=CKSHA,paddleocr_ref='4e6eab977faffe8d1210773c30c0a346f8a32782',official_head_already_matches_shx=official_head_equal,loaded_exact_shapes=len(sd),cases=[])
    for fused in (False,True):
        if fused:
            for layer in net.backbone.sublayers():
                if hasattr(layer,'rep'): layer.rep()
        i=0
        for n,w in sizes:
            xs=np.stack([sample(s,w,font) for s in samples[i:i+n]]);i+=n
            direct=full.run(None,{'x':xs})[0]
            with paddle.no_grad():
                y=net.head(net.backbone(paddle.to_tensor(xs))).numpy()
            report['cases'].append(dict(fused=fused,batch=n,width=w,dims=list(y.shape),max_abs_error=float(abs(y-direct).max()),argmax_mismatches=int((y.argmax(-1)!=direct.argmax(-1)).sum()),decoded_matches=texts(y,alpha)==texts(direct,alpha)))
    print(json.dumps(report,indent=2));Path('official_check.json').write_text(json.dumps(report,indent=2)+'\n')
    assert all(x['decoded_matches'] and x['argmax_mismatches']==0 and x['max_abs_error']<2e-3 for x in report['cases'])
if __name__=='__main__':main()
