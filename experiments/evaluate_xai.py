from collections import defaultdict
from copy import deepcopy
from time import perf_counter
import json,resource,sys,hashlib
import numpy as np,pandas as pd,torch,cv2
from src.model_loader import load,ROOT,TABLE,SHARED,SHA
from src.explain import predict,explain,METHODS
from src.xai_metrics import order,evidence,local,similarity,curve
from .shared import dataset,frame,D

def memory():
 return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1048576 if sys.platform=='darwin' else 1024)

def run():
 d=dataset()
 start=perf_counter();net=load();load_s=perf_counter()-start
 print('Load',load_s,flush=True)
 pairs=d['pairs'];x=frame(pairs[0][0]).tensor()
 predict(net,x)
 for m in METHODS:explain(net,x,pairs[0][1],m)
 sig=hashlib.sha256((SHA+json.dumps(d)).encode())
 for path in sorted([*(ROOT/'src').glob('*.py'),ROOT/'experiments/evaluate_xai.py']):
  if path.name in ('model_loader.py','imaging.py','explain.py','xai_metrics.py','evaluate_xai.py'):sig.update(path.read_bytes())
 folder=D/sig.hexdigest()[:16];folder.mkdir(exist_ok=True)
 allrows=defaultdict(list)
 for i,(key,t) in enumerate(pairs):
  out=folder/f'{i}.json'
  if not out.exists():
   a=defaultdict(list);rng=np.random.default_rng(412+i)
   x=frame(key).tensor()
   score,inf=predict(net,x)
   blur=torch.tensor(cv2.GaussianBlur(x.numpy()[0,0],(0,0),12))[None,None]
   zero=torch.zeros_like(x)
   boxes=[b for n,b in d['records'][key]['boxes'] if n==t]
   maps={};rank={'Random':rng.permutation(49)}
   perturb={'noise':x+torch.tensor(rng.normal(0,10.24,x.shape),dtype=x.dtype),'brightness':x+20.48,'contrast':x*1.02}
   changed={k:predict(net,z.clamp(-1024,1024))[0][t] for k,z in perturb.items()}
   if i<3:
    torch.manual_seed(412+i);temp=deepcopy(net)
    temp.classifier.reset_parameters()
   for seq,m in enumerate(rng.permutation(METHODS).tolist()):
    meta=dict(pair=i+1,target=t,method=m)
    orig,elapsed,delta=explain(net,x,t,m);maps[m]=orig
    pos=evidence(orig)
    a['xai_raw_results'].append(dict(**meta,score=score[t],delta=delta,valid=pos is not None,positive=float(orig.clip(0).sum()),negative=float(orig.clip(max=0).sum())))
    a['computational_performance'].append(dict(**meta,position=seq+1,inference=inf,explanation=elapsed,total=inf+elapsed,peak_rss_mib=memory()))
    if pos is not None:
     rank[m]=order(pos)
     if boxes:a['localisation_results'].append(dict(**meta,**local(pos,boxes)))
    for k,z in perturb.items():
     b,_,dd=explain(net,z.clamp(-1024,1024),t,m);maps[m+k]=b
     shift=changed[k]-score[t]
     a['stability_results'].append(dict(**meta,perturbation=k,shift=shift,large=abs(shift)>.05,delta=dd,**similarity(orig,b)))
    if i<3:
     for k,n,img,lab,base in [('head reset',temp,x,t,None),('other target',net,x,SHARED[(SHARED.index(t)+1)%7],None),('constant',net,zero,t,None),('blur IG',net,x,t,blur)]:
      if k=='blur IG' and m!=METHODS[2]:continue
      b,_,dd=explain(n,img,lab,m,baseline=base);maps[m+k]=b
      a['sanity'].append(dict(**meta,control=k,valid=evidence(b) is not None,delta=dd,**similarity(orig,b)))
   if i<3:del temp
   for base,img in [('blur',blur),('zero',zero)][:2 if i<3 else 1]:
    for m,idx in rank.items():
     vals=curve(net,x,t,img,idx)
     for kind,y in zip(['deletion','insertion'],vals):
      for k,v in enumerate(y):
       a[kind+'_results'].append(dict(pair=i+1,target=t,method=m,baseline=base,fraction=k/7,score=v,change=v-y[0]))
   np.savez_compressed(folder/f'{i}.npz',**maps)
   temp_path=out.with_suffix('.tmp');temp_path.write_text(json.dumps(a,default=float));temp_path.replace(out)
  for name,rows in json.loads(out.read_text()).items():allrows[name].extend(rows)
  print(i+1,round(memory()),flush=True)
 for name,rows in allrows.items():pd.DataFrame(rows).to_csv(TABLE/(name+'.csv'),index=False)
 (D/'active').write_text(folder.name)
 print('Peak',memory())
if __name__=='__main__':run()
