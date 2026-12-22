"""Lossless extraction/reinsertion of the existing DRenamer SHX model's CTC head.

extract --source PATH --out DIR produces baseline.onnx (byte copy), encoder.onnx,
head.npz (W [120,519], b [519]), alphabet.json and manifest.json. patch replaces
only the two raw float32 blobs. Both actions are pinned to the tested b3ebb35
eslav ONNX, and reject a differently structured model or dictionary.
"""
import argparse, copy, hashlib, json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
SHA = '6fd784e3f57ca6876795a2f3b20d04da41ffbf72b8aaed18ddb8e3e24ea7d5c1'
W_NAME = 'linear_8.w_0'
B_NAME = 'linear_8.b_0'
FEATURE = 'p2o.pd_op.transpose.8.0'
def digest(b): return hashlib.sha256(b).hexdigest()
def get(m,n):
    return next(t for t in m.graph.initializer if t.name==n)
def load_checked(path):
    blob=Path(path).read_bytes()
    if digest(blob)!=SHA: raise ValueError('not the b3ebb35 eslav baseline')
    m=onnx.load_model_from_string(blob)
    nodes=list(m.graph.node)
    if [n.op_type for n in nodes[-4:]]!=['MatMul','Add','Identity','Softmax']: raise ValueError('not expected head')
    if list(nodes[-4].input)!=[FEATURE,W_NAME] or list(nodes[-3].input)!=[nodes[-4].output[0],B_NAME] or list(nodes[-2].input)!=list(nodes[-3].output) or list(nodes[-1].input)!=list(nodes[-2].output) or nodes[-1].output[0]!=m.graph.output[0].name or next(x.i for x in nodes[-1].attribute if x.name=='axis')!=2: raise ValueError('head wiring')
    w,b=(get(m,s) for s in (W_NAME,B_NAME))
    if list(w.dims)!=[120,519] or list(b.dims)!=[519] or not all(t.data_type==TensorProto.FLOAT and t.raw_data for t in (w,b)): raise ValueError('unexpected head tensors')
    chars=next(t.value for t in m.metadata_props if t.key=='character')
    alphabet=['']+[s.rstrip('\r') for s in chars.rstrip('\r\n').split('\n')]+[' ']
    if len(alphabet)!=519 or len(set(alphabet))!=len(alphabet): raise ValueError('unexpected alphabet')
    return blob,m,alphabet
def extract(src,d):
    blob,m,alpha=load_checked(src)
    d.mkdir(exist_ok=True,parents=True)
    (d/'baseline.onnx').write_bytes(blob)
    np.savez(d/'head.npz',W=numpy_helper.to_array(get(m,W_NAME)), b=numpy_helper.to_array(get(m,B_NAME)))
    (d/'alphabet.json').write_text(json.dumps(alpha,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    encoder=copy.deepcopy(m)
    del encoder.graph.node[-4:]
    for n in (W_NAME,B_NAME):
        t=get(encoder,n)
        encoder.graph.initializer.remove(t)
    del encoder.graph.output[:]
    encoder.graph.output.append(helper.make_tensor_value_info(FEATURE,TensorProto.FLOAT,['N','T',120]))
    onnx.checker.check_model(encoder)
    (d/'encoder.onnx').write_bytes(encoder.SerializeToString())
    meta=dict(source_commit='b3ebb35710574117a06d3ad65b1229c364380861',graph_sha256=SHA,encoder_sha256=digest((d/'encoder.onnx').read_bytes()),W_sha256=digest(get(m,W_NAME).raw_data),b_sha256=digest(get(m,B_NAME).raw_data),character_sha256=digest(m.metadata_props[0].value.encode('utf-8')),W_shape=[120,519],b_shape=[519],input=m.graph.input[0].name,features=FEATURE,probabilities=m.graph.output[0].name,blank=0,space=518,opset=m.opset_import[0].version,ir=m.ir_version,nodes_before=len(m.graph.node),nodes_encoder=len(encoder.graph.node),initializers_total=len(m.graph.initializer))
    (d/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
def patch(src,params,out):
    base,m,_=load_checked(src)
    arr=np.load(params,allow_pickle=False)
    if set(arr.files)!={'W','b'}: raise ValueError('expected W and b arrays')
    if Path(src).resolve()==Path(out).resolve(): raise ValueError('do not overwrite the baseline')
    if Path(out).exists(): raise ValueError('output file already exists')
    original={}
    for k,n,shape in [('W',W_NAME,(120,519)),('b',B_NAME,(519,))]:
        a=arr[k]
        if a.dtype!=np.float32 or a.shape!=shape or not np.isfinite(a).all(): raise ValueError(k+': invalid dtype/shape/NaN')
        tensor=get(m,n); original[n]=tensor.raw_data
        tensor.raw_data=np.ascontiguousarray(a,dtype='<f4').tobytes()
    onnx.checker.check_model(m)
    result=m.SerializeToString()
    # Restoring only the head must produce the exact baseline bytes, not just
    # a graph deemed equivalent by a structural comparator.
    for n,data in original.items(): get(m,n).raw_data=data
    if m.SerializeToString()!=base: raise ValueError('round trip does not restore original bytes')
    Path(out).write_bytes(result)
    return digest(result)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('extract');a.add_argument('--source',required=True,type=Path);a.add_argument('--out',required=True,type=Path)
    a=sub.add_parser('patch');a.add_argument('--source',required=True,type=Path);a.add_argument('--head',required=True,type=Path);a.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    if a.action=='extract':extract(a.source,a.out)
    else:print(patch(a.source,a.head,a.out))
