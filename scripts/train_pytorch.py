"""CPU FP64 PyTorch reference; optional benchmark dependency only."""
import argparse
import ctypes as C
import math
import struct
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def load_idx(images, labels):
    a, b = bytearray(Path(images).read_bytes()), bytearray(Path(labels).read_bytes())
    magic, n, h, w = struct.unpack_from('>4I', a)
    lm, ln = struct.unpack_from('>2I', b)
    if (magic, lm, h, w) != (2051, 2049, 28, 28) or not n or ln != n or len(a) != 16+n*784 or len(b) != 8+n or max(b[8:]) >= 10:
        raise ValueError('Invalid MNIST IDX files')
    return torch.frombuffer(a, dtype=torch.uint8, offset=16).reshape(n,784), torch.frombuffer(b, dtype=torch.uint8, offset=8)


def init_model(helper, hidden):
    # C weights are row-major [in,out]; torch Linear stores [out,in].
    m = nn.Sequential(nn.Linear(784, hidden, dtype=torch.float64), nn.ReLU(), nn.Linear(hidden,10,dtype=torch.float64))
    w1, b1, w2, b2 = (torch.empty(s,dtype=torch.float64) for s in ((784,hidden),(hidden,),(hidden,10),(10,)))
    helper.bench_initial.argtypes = [C.c_size_t]+[C.c_void_p]*4
    helper.bench_initial.restype = C.c_int
    if not helper.bench_initial(hidden, *(t.data_ptr() for t in (w1,b1,w2,b2))):
        raise RuntimeError('C initialization failed')
    with torch.no_grad():
        m[0].weight.copy_(w1.T); m[0].bias.copy_(b1)
        m[2].weight.copy_(w2.T); m[2].bias.copy_(b2)
    return m


def save_model(model, path, hidden):
    # Same CNNMOD1 format; no optimizer state.
    with open(path,'wb') as f:
        f.write(struct.pack('<8s4Q',b'CNNMOD1\0',3,784,hidden,10))
        for layer in (model[0],model[2]):
            for t in (layer.weight.T,layer.bias):
                t = t.detach().contiguous()
                f.write(C.string_at(t.data_ptr(),t.numel()*8))


@torch.inference_mode()
def evaluate(model, x, y, batch):
    start = time.perf_counter(); correct = 0
    for i in range(0,len(y),batch):
        p = model(x[i:i+batch].to(torch.float64)/255.0).softmax(dim=1)
        correct += int((p.argmax(1)==y[i:i+batch]).sum())
    return correct/len(y), time.perf_counter()-start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths',nargs=4); p.add_argument('--helper',required=True)
    p.add_argument('--epochs',type=int,default=10); p.add_argument('--threads',type=int,default=1)
    p.add_argument('--optimizer',choices=('sgd','adam'),default='sgd'); p.add_argument('--model')
    a=p.parse_args()
    if a.epochs<1 or a.threads<1 or C.sizeof(C.c_size_t)!=8: p.error('Positive epochs/threads and 64-bit host required')
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    helper=C.CDLL(a.helper); helper.bench_shuffle.argtypes=[C.c_void_p,C.c_size_t,C.POINTER(C.c_uint64)]; helper.bench_shuffle.restype=None
    x,y=load_idx(*a.paths[:2]); tx,ty=load_idx(*a.paths[2:]); hidden=128; batch=64
    model=init_model(helper,hidden); lr=0.1 if a.optimizer=='sgd' else 0.001
    if a.optimizer=='sgd': opt=torch.optim.SGD(model.parameters(),lr=lr,foreach=False,fused=False)
    else: opt=torch.optim.Adam(model.parameters(),lr=lr,betas=(0.9,0.999),eps=1e-8,foreach=False,fused=False)
    indices=torch.arange(len(y),dtype=torch.int64); state=C.c_uint64(123); params=sum(t.numel() for t in model.parameters())
    total=0.0
    print(f'train_samples={len(y)} test_samples={len(ty)} parameters={params} epochs={a.epochs} batch=64 lr={lr} hidden=128 optimizer={a.optimizer} threads={a.threads} torch={torch.__version__}',flush=True)
    print('epoch,train_loss,train_accuracy,test_accuracy,train_seconds,inference_seconds',flush=True)
    for ep in range(1,a.epochs+1):
        start=time.perf_counter(); helper.bench_shuffle(indices.data_ptr(),len(y),C.byref(state)); loss=0.0; correct=0
        for i in range(0,len(y),batch):
            ids=indices[i:i+batch]; bx=x[ids].to(torch.float64)/255.0; by=y[ids].to(torch.long)
            opt.zero_grad(set_to_none=True); logits=model(bx); value=F.cross_entropy(logits,by)
            loss+=float(value.detach())*len(ids); correct+=int((logits.detach().argmax(1)==by).sum())
            value.backward(); opt.step()
        elapsed=time.perf_counter()-start; total+=elapsed; loss/=len(y)
        if not math.isfinite(loss): raise RuntimeError('Nonfinite loss')
        acc,infer=evaluate(model,tx,ty,batch)
        print(f'{ep},{loss:.9f},{correct/len(y):.6f},{acc:.6f},{elapsed:.6f},{infer:.6f}',flush=True)
    single_acc,single=evaluate(model,tx,ty,1)
    if single_acc!=acc: raise RuntimeError('Inference batch sizes disagree')
    if a.model: save_model(model,a.model,hidden)
    print(f'final_train_loss={loss:.9f} test_accuracy={acc:.6f} total_train_seconds={total:.6f} final_inference_seconds={infer:.6f} inference_us_per_sample={infer*1e6/len(ty):.3f} single_inference_us_per_sample={single*1e6/len(ty):.3f} parameters={params}',flush=True)

if __name__=='__main__': main()
