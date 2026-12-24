"""Post hoc sensitivity only. Never replace the original 16-step results."""
import pandas as pd
from src.explain import explain,METHODS
from src.model_loader import load,TABLE
from .shared import frame,dataset
def run():
 net=load();d=dataset()
 ig=pd.read_csv(TABLE/'xai_raw_results.csv').dropna(subset=['delta'])
 rows=[]
 for i in ig.delta.abs().nlargest(3).index:
  p=int(ig.loc[i,'pair']);k,t=d['pairs'][p-1]
  a,tm,delta=explain(net,frame(k).tensor(),t,METHODS[2],64)
  rows.append(dict(pair=p,delta16=ig.loc[i,'delta'],delta64=delta))
 pd.DataFrame(rows).to_csv(TABLE/'convergence.csv',index=False)
if __name__=='__main__':run()
