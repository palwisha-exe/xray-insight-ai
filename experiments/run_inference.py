import pandas as pd
from .shared import dataset,frame,D
from src.model_loader import load,TABLE,LABELS,SHARED,INFO
from src.explain import predict

def run():
 d=dataset();net=load()
 rows=[];private=[]
 for j,k in enumerate(d['classification']):
  sc,dt=predict(net,frame(k).tensor())
  rows.append(dict(case=j+1,seconds=dt,**sc))
  for n in SHARED:
   private.append(dict(case=j+1,label=n,ref=int(n in d['records'][k]['labels']),score=sc[n],threshold=INFO['op_threshs'][LABELS[n]]))
 pd.DataFrame(rows).to_csv(TABLE/'raw_predictions.csv',index=False)
 pd.DataFrame(private).to_csv(D/'references.csv',index=False)
if __name__=='__main__':run()
