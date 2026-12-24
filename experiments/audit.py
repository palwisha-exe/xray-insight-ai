"""Self-audit via class ranks, geometric mask construction and independent integrations."""
import json,hashlib,statistics
import numpy as np,pandas as pd,torch
from scipy.stats import rankdata
from scipy.special import expit
from scipy.ndimage import zoom
from src.model_loader import ROOT,TABLE,load,SHARED,LABELS,INFO
from .shared import dataset,D,frame
from .summarize import read
from src.explain import METHODS
def close(a,b,tol=1e-7):np.testing.assert_allclose(a,b,atol=tol,rtol=tol,equal_nan=True)
def audit():
 d=dataset();c=d['classification'];pairs=d['pairs'];keys=[k for k,t in pairs]
 for cohort in [c,keys]:
  assert len(cohort)==len({d['records'][k]['pid'] for k in cohort})
 assert len(set(c+keys))==len({hashlib.sha256(frame(k).gray.tobytes()).digest() for k in set(c+keys)})
 net=load()
 assert net.op_threshs is None and not net.apply_sigmoid and not net.training
 pred=read('raw_predictions')
 with torch.no_grad():
  for j,k in enumerate(c):
   x=frame(k).tensor()
   a=net.features(x).relu()[0].numpy()
   assert a.shape==(1024,7,7)
   logits=net.classifier.weight.numpy()@a.mean((1,2))+net.classifier.bias.numpy()
   close([pred[n][j] for n in LABELS],expit(logits)[list(LABELS.values())],1e-5)
 def ranks(y,s):
  pos=y==1;neg=~pos
  if not pos.any() or not neg.any():return [np.nan,np.nan]
  g=np.argsort(-s);hits=np.cumsum(y[g]);end=np.r_[s[g][:-1]!=s[g][1:],True]
  ap=np.sum(np.diff(np.r_[0,hits[end]])*(hits/np.arange(1,len(y)+1))[end])/pos.sum()
  auc=(rankdata(s)[pos].sum()-pos.sum()*(pos.sum()+1)/2)/(pos.sum()*neg.sum())
  return [auc,ap]
 cl=read('classification_metrics')
 for row in cl.itertuples():
  n=row.label;s=pred[n].to_numpy();y=np.array([int(n in d['records'][k]['labels']) for k in c])
  close([row.AUROC,row.AP],ranks(y,s))
  mask=s>=INFO['op_threshs'][LABELS[n]]
  close([row.TN,row.FP,row.FN,row.TP],np.bincount(y*2+mask,minlength=4))
  if np.isfinite(row.bootstrap_n):
   b=np.array([ranks(y[ix],s[ix]) for ix in np.random.default_rng(412).integers(0,len(y),(1000,len(y)))])
   close([row.AUROC_lo,row.AP_lo,row.AUROC_hi,row.AP_hi],np.nanpercentile(b,[2.5,97.5],axis=0).ravel())
 close(read('macro').iloc[0],cl[['AUROC','AP']].mean())
 raw=read('xai_raw_results')
 path=D/(D/'active').read_text()
 assert len(raw)==3*len(pairs) and raw.valid.all()
 stability=read('stability_results');loc=read('localisation_results')
 match=0
 for i,(k,t) in enumerate(pairs):
  with np.load(path/f'{i}.npz') as store,torch.no_grad():
   x=frame(k).tensor()
   row=raw[raw.pair==i+1].set_index('method')
   h=LABELS[t];logit=float(net(x)[0,h])
   close(row.score.values,expit(logit),1e-5)
   match+=int((expit(logit)>=INFO['op_threshs'][h])==(t in d['records'][k]['labels']))
   ig=store[METHODS[2]]
   close(ig.sum(dtype=float)-logit+float(net(torch.zeros_like(x))[0,h]),row.delta[METHODS[2]],1e-4)
   features=net.features(x).relu()[0].numpy()
   w=net.classifier.weight[h].numpy()/49
   for m in METHODS:
    p=np.maximum(0,store[m].astype(float))
    close(p.sum(),row.positive[m],1e-5)
    if m!=METHODS[2]:
     coeff=w if m==METHODS[0] else 49*w**2*np.maximum(w,0)/(2*w**2+features.sum((1,2))*w**3+1e-6)
     coarse=np.maximum(0,(features*coeff[:,None,None]).sum(0))
     close(p,zoom(coarse,32,order=1,grid_mode=True,mode='nearest'),2e-5)
    for st in stability[(stability.pair==i+1)&(stability.method==m)].itertuples():
     q=np.maximum(0,store[m+st.perturbation].astype(float))
     u,v=p-p.mean(),q-q.mean()
     close(st.r,(u*v).sum()/np.linalg.norm(u)/np.linalg.norm(v))
     def top(a):return set(sorted(range(49),key=lambda j:-a[j//7*32:j//7*32+32,j%7*32:j%7*32+32].sum())[:10])
     close(st.iou,len(top(p)&top(q))/len(top(p)|top(q)))
    mask=np.zeros_like(p,bool)
    for n,box in d['records'][k]['boxes']:
     if n!=t:continue
     l,b,width,height=box
     x1,y1,x2,y2=np.clip(np.ceil(np.array([l,b,l+width,b+height])*224/1024-.5).astype(int),0,224)
     mask[y1:y2,x1:x2]=True
    if mask.any():
     r=loc[(loc.pair==i+1)&(loc.method==m)].iloc[0]
     close([r.energy,r.area,r.hit],[p[mask].sum()/p.sum(),mask.mean(),int(mask.ravel()[p.argmax()])])
 auc=read('auc')
 for kind in ['deletion','insertion']:
  curves=read(kind+'_results')
  for (i,m,b),g in curves.groupby(['pair','method','baseline']):
   vals=g.score.values
   close(g.fraction,np.arange(8)/7);close(g.change,vals-vals[0])
   close(vals[0 if kind=='deletion' else -1],raw[raw.pair==i].score.iloc[0])
   close(sum((vals[:-1]+vals[1:])/14),auc[(auc.pair==i)&(auc.method==m)&(auc.metric==kind)&(auc.baseline==b)].value.iloc[0])
 perf=read('computational_performance');close(perf.total,perf.inference+perf.explanation)
 def series(metric,m):
  if metric in ['deletion','insertion']:return auc[(auc.method==m)&(auc.metric==metric)&(auc.baseline=='blur')].set_index('pair').value
  if metric=='energy_minus_area':return series('energy',m)-series('area',m)
  df=stability if metric in ['r','iou','ssim'] else loc if metric in loc else perf
  return df[df.method==m].groupby('pair')[metric].mean()
 for name in ['statistical_summary','paired_differences']:
  for r in read(name).itertuples():
   if name=='statistical_summary':v=series(r.metric,r.method)
   else:
    l,h=r.contrast.split(' minus ');v=series(r.metric,l)-series(r.metric,h)
   v=v.sort_index().dropna().to_numpy()
   close([r.n,r.mean,r.sd,r.median,r.iqr],[len(v),statistics.mean(v),statistics.stdev(v),statistics.median(v),np.subtract(*np.percentile(v,[75,25]))])
   close([r.lo,r.hi],np.percentile(v[np.random.default_rng(412).integers(0,len(v),(1000,len(v)))].mean(1),[2.5,97.5]))
 print('Verified',len(c),'classification images,',len(raw),'primary maps,',len(auc),'curve integrals,',len(stability),'stability rows,',len(loc),'box rows. Threshold matches',match,'of',len(pairs))
if __name__=='__main__':audit()
