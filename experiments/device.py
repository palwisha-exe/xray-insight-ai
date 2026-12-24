from src.model_loader import load,ROOT,LABELS,INFO
from src.imaging import load_image
from src.explain import predict,explain,METHODS
import torch,numpy as np,json,time,platform,sys
def check():
 x=load_image((ROOT/'assets/sample.jpeg').read_bytes()).tensor()
 start=time.perf_counter();n=load();out=dict(python=platform.python_version(),arch=platform.machine(),torch=str(torch.__version__),parameters=sum(p.numel() for p in n.parameters()),load_s=time.perf_counter()-start,mps_available=torch.backends.mps.is_available())
 for device in (['cpu','mps'] if out['mps_available'] else ['cpu']):
  try:
   n=n.to(device);v=x.to(device);predict(n,v)
   s,dt=predict(n,v)
   results=[explain(n,v,'Effusion',m) for m in METHODS]
   scores=np.array(list(s.values()))
   out[device]=dict(inference=dt,times=[z[1] for z in results],repeat_max=float(np.max(abs(scores-np.array(list(predict(n,v)[0].values()))))))
   if device=='cpu':ref=scores;maps=results
   else:
    out['max_score_difference']=float(abs(scores-ref).max())
    out['map_correlations']=[float(np.corrcoef(z[0].flatten(),r[0].flatten())[0,1]) for z,r in zip(results,maps)]
  except Exception as e:out[device]=type(e).__name__
 print(out)
 (ROOT/'results/environment.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':check()
