"""Interleaved C vs PyTorch CPU comparison, with an optional synthetic parity test."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import platform
import statistics
import struct
import subprocess as sp
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def run(cmd, **kw):
    return sp.run([str(v) for v in cmd],cwd=ROOT,check=True,**kw)


def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def timed(cmd, prefix, env):
    rss=prefix.with_suffix('.rss'); log=prefix.with_suffix('.log')
    with log.open('w') as f:
        run(['/usr/bin/time','-f','%M','-o',rss,*cmd],stdout=f,stderr=sp.STDOUT,env=env)
    line=next(s for s in log.read_text().splitlines() if s.startswith('final_train_loss='))
    fields=dict(v.split('=',1) for v in line.split()); fields['peak_rss_kib']=rss.read_text().strip()
    return fields


def compare_models(a,b):
    a,b=a.read_bytes(),b.read_bytes()
    if a[:40]!=b[:40] or len(a)!=len(b): raise RuntimeError('Model formats differ')
    error=max(abs(x[0]-y[0]) for x,y in zip(struct.iter_unpack('<d',a[40:]),struct.iter_unpack('<d',b[40:])))
    if not error<1e-8: raise RuntimeError(f'Synthetic parameter parity failed: {error}')
    return error


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=10); p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--threads',type=int,nargs='+',default=[1,2]); p.add_argument('--optimizers',nargs='+',choices=['sgd','adam'],default=['sgd','adam'])
    p.add_argument('--smoke',action='store_true'); p.add_argument('--out',type=Path)
    a=p.parse_args()
    if min(a.epochs,a.repeats,*a.threads)<1 or len(set(a.threads))!=len(a.threads) or len(set(a.optimizers))!=len(a.optimizers): p.error('Use positive values and unique configurations')
    flags=Path('/proc/cpuinfo').read_text().split()
    if not all(s in flags for s in ('avx2','fma')): p.error('AVX2 and FMA CPU flags required')
    out=(a.out or ROOT/'results'/('pytorch-smoke' if a.smoke else 'pytorch')).resolve(); out.mkdir(parents=True,exist_ok=True)
    cc=os.environ.get('CC','gcc'); modes={'sgd':'auto','adam':'avx2'}
    env=dict(os.environ,OMP_DYNAMIC='FALSE')
    torch_info=run([sys.executable,'-c','import torch; print(torch.__version__); print(torch.__config__.show())'],capture_output=True,text=True,env=env).stdout
    paths=[ROOT/'data'/name for name in ('train-images-idx3-ubyte','train-labels-idx1-ubyte','t10k-images-idx3-ubyte','t10k-labels-idx1-ubyte')]
    for mode in set(modes[o] for o in a.optimizers): run(['make','OPENMP=1',f'SIMD={mode}',f'CC={cc}','all'])
    if a.smoke:
        build=ROOT/f'build-omp-{modes[a.optimizers[0]]}'
        paths=[build/name for name in ('synthetic-train-images','synthetic-train-labels','synthetic-test-images','synthetic-test-labels')]
        run([build/'test_idx',*paths])
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp); helper=tmp/'bench.so'
        run([cc,'-O3','-std=c11','-fPIC','-shared','-mavx2','-mfma','-Iinclude','examples/benchmark_helpers.c','src/matrix.c','src/nn.c','src/mnist.c','-lm','-o',helper])
        (out/'environment.txt').write_text(f'{platform.system()} {platform.release()} {platform.machine()}\n'+run(['lscpu'],capture_output=True,text=True).stdout+run([cc,'--version'],capture_output=True,text=True).stdout+torch_info+f'epochs={a.epochs} repeats={a.repeats} threads={a.threads} optimizers={a.optimizers} smoke={a.smoke}\n'+ '\n'.join(f'{digest(v)}  {v.name}' for v in paths)+'\n')
        rows=[]
        names=['optimizer','threads','repeat','backend','simd','train_seconds','test_accuracy','train_loss','inference_us_batch1','inference_us_batch64','peak_rss_kib']
        with (out/'runs.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=names);writer.writeheader()
            for rep in range(1,a.repeats+1):
                for opt in a.optimizers:
                    for threads in a.threads:
                        lr='0.1' if opt=='sgd' else '0.001'; mode=modes[opt]; results={}
                        cmodel=tmp/'c.bin'; pmodel=tmp/'torch.bin'
                        commands={'c':[ROOT/f'build-omp-{mode}'/'train_mnist',*paths,a.epochs,64,lr,128,cmodel if a.smoke else '-',opt,threads], 'pytorch':[sys.executable,ROOT/'scripts/train_pytorch.py',*paths,'--helper',helper,'--epochs',a.epochs,'--threads',threads,'--optimizer',opt]+(['--model',pmodel] if a.smoke else [])}
                        for backend in (('c','pytorch') if rep%2 else ('pytorch','c')):
                            prefix=out/f'{opt}-t{threads}-r{rep}-{backend}'; print(prefix.name,flush=True)
                            v=timed(commands[backend],prefix,env);results[backend]=v
                            row=dict(optimizer=opt,threads=threads,repeat=rep,backend=backend,simd=mode if backend=='c' else 'torch',train_seconds=float(v['total_train_seconds']),test_accuracy=float(v['test_accuracy']),train_loss=float(v['final_train_loss']),inference_us_batch1=float(v.get('single_inference_us_per_sample',v['inference_us_per_sample'])),inference_us_batch64=float(v['inference_us_per_sample']) if backend=='pytorch' else '',peak_rss_kib=int(v['peak_rss_kib']))
                            rows.append(row);writer.writerow(row);f.flush()
                        if a.smoke:
                            error=compare_models(cmodel,pmodel)
                            if results['c']['test_accuracy']!=results['pytorch']['test_accuracy']: raise RuntimeError('Synthetic accuracy mismatch')
                            print(f'Synthetic parameter parity PASS: max_abs_error={error:.3e}',flush=True)
        names=['optimizer','threads','backend','median_train_seconds','median_test_accuracy','median_train_loss','median_inference_us_batch1','median_inference_us_batch64','median_peak_rss_kib','speedup_vs_c']
        with (out/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=names);writer.writeheader()
            for opt in a.optimizers:
                for threads in a.threads:
                    def group(b): return [r for r in rows if r['optimizer']==opt and r['threads']==threads and r['backend']==b]
                    def med(rs,k): return statistics.median(r[k] for r in rs if r[k]!='') if any(r[k]!='' for r in rs) else ''
                    base=med(group('c'),'train_seconds')
                    for backend in ('c','pytorch'):
                        rs=group(backend); t=med(rs,'train_seconds')
                        writer.writerow(dict(optimizer=opt,threads=threads,backend=backend,median_train_seconds=t,median_test_accuracy=med(rs,'test_accuracy'),median_train_loss=med(rs,'train_loss'),median_inference_us_batch1=med(rs,'inference_us_batch1'),median_inference_us_batch64=med(rs,'inference_us_batch64'),median_peak_rss_kib=med(rs,'peak_rss_kib'),speedup_vs_c=base/t))
    print((out/'summary.csv').read_text(),end='')

if __name__=='__main__': main()
