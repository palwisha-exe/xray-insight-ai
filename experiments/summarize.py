import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve,precision_recall_curve,confusion_matrix
from itertools import combinations
from src.model_loader import TABLE,ROOT
from src.explain import METHODS

def write(df,name):df.to_csv(TABLE/(name+'.csv'),index=False)
def read(name):return pd.read_csv(TABLE/(name+'.csv'))
def ratio(n,d):return n/d if d else np.nan
def classification(d):
 y=d.ref.to_numpy();s=d.score.to_numpy()
 mask=np.isin(y,[0,1])&np.isfinite(s)
 y,s=y[mask].astype(int),s[mask]
 cut=d.threshold.iloc[0]
 tn,fp,fn,tp=confusion_matrix(y,s>=cut,labels=[0,1]).ravel()
 out=dict(positive=tp+fn,negative=tn+fp,uncertain=int((d.ref==-1).sum()),missing=int(d.ref.isna().sum()),threshold=cut,TP=tp,TN=tn,FP=fp,FN=fn,sensitivity=ratio(tp,tp+fn),specificity=ratio(tn,tn+fp),precision=ratio(tp,tp+fp),F1=ratio(2*tp,2*tp+fp+fn),AUROC=np.nan,AP=np.nan)
 curves=[]
 if len(np.unique(y))==2:
  out.update(AUROC=roc_auc_score(y,s),AP=average_precision_score(y,s))
  f,t,_=roc_curve(y,s);p,r,_=precision_recall_curve(y,s)
  curves=[dict(kind=k,x=a,y=b) for k,x,z in [('ROC',f,t),('PR',r,p)] for a,b in zip(x,z)]
  if min(tp+fn,tn+fp)>=5:
   vals=[]
   for idx in np.random.default_rng(412).integers(0,len(y),(1000,len(y))):
    if len(np.unique(y[idx]))==2:vals.append((roc_auc_score(y[idx],s[idx]),average_precision_score(y[idx],s[idx])))
   out['bootstrap_n']=len(vals)
   for k,v in zip(['AUROC','AP'],np.array(vals).T):
    out[k+'_lo'],out[k+'_hi']=np.quantile(v,[.025,.975])
 return out,curves

def classify():
 data=pd.read_csv(ROOT/'data/external/references.csv')
 records=[];curves=[]
 for label,d in data.groupby('label'):
  row,points=classification(d)
  records.append(dict(label=label,**row))
  curves.extend(dict(label=label,**p) for p in points)
 df=pd.DataFrame(records)
 write(df,'classification_metrics');write(pd.DataFrame(curves),'classification_curves')
 write(df[['AUROC','AP']].mean().to_frame().T,'macro')

def stats(x):
 x=np.array(pd.Series(x).dropna(),float)
 if not len(x):return dict(n=0)
 q=np.percentile(x,[25,50,75])
 lo,hi=np.percentile(np.random.default_rng(412).choice(x,(1000,len(x))).mean(1),[2.5,97.5])
 return dict(n=len(x),mean=x.mean(),sd=x.std(ddof=1) if len(x)>1 else np.nan,median=q[1],q1=q[0],q3=q[2],iqr=q[2]-q[0],lo=lo,hi=hi)
def summarize():
 auc=[]
 for kind in ('deletion','insertion'):
  write(read(kind+'_results').groupby(['baseline','method','fraction'],as_index=False).score.mean(),kind+'_means')
  for (i,m,b),g in read(kind+'_results').groupby(['pair','method','baseline']):
   g=g.sort_values('fraction')
   auc.append(dict(pair=i,method=m,baseline=b,metric=kind,value=np.trapezoid(g.score,g.fraction)))
 a=pd.DataFrame(auc);write(a,'auc')
 metrics={k:g for k,g in a[a.baseline=='blur'].groupby('metric')}
 for file,cols in [('stability_results',['r','iou','ssim']),('computational_performance',['inference','explanation','total']),('localisation_results',['hit','energy','area','overlap'])]:
  if not (TABLE/(file+'.csv')).exists():continue
  df=read(file)
  if file=='localisation_results':df['energy_minus_area']=df.energy-df.area;cols.append('energy_minus_area')
  if file=='stability_results':
   write(df.groupby(['method','perturbation','large']).agg(n=('pair','size'),mean_r=('r','mean'),mean_iou=('iou','mean'),mean_ssim=('ssim','mean')).reset_index(),'stability_strata')
  for k in cols:metrics[k]=df.groupby(['pair','method'])[k].mean().rename('value').reset_index()
 rows=[];paired=[]
 for k,g in metrics.items():
  pivot=g.pivot(index='pair',columns='method',values='value')
  for m in pivot:rows.append(dict(metric=k,method=m,**stats(pivot[m])))
  for m,n in combinations(pivot,2):paired.append(dict(metric=k,contrast=m+' minus '+n,**stats(pivot[m]-pivot[n])))
 write(pd.DataFrame(rows),'statistical_summary');write(pd.DataFrame(paired),'paired_differences')
if __name__=='__main__':
 classify()
 if (TABLE/'xai_raw_results.csv').exists():summarize()
