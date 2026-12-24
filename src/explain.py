from time import perf_counter
import numpy as np,torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients
from .model_loader import LABELS,LOCK
METHODS=['Grad-CAM','Grad-CAM++','Integrated Gradients']
def sync(x):
 if x.device.type=='mps':torch.mps.synchronize()

def predict(net,x):
 if x.shape!=(1,1,224,224) or not torch.isfinite(x).all():raise ValueError('Invalid model input')
 with LOCK,torch.no_grad():
  sync(x);start=perf_counter()
  z=net(x)
  sync(x);elapsed=perf_counter()-start
  if z.shape!=(1,18) or not torch.isfinite(z).all():raise ValueError('Invalid model output')
  return {n:float(z[0,i].sigmoid()) for n,i in LABELS.items()},elapsed

def explain(net,x,target,method,steps=16,baseline=None):
 i=LABELS[target]
 if method not in METHODS:raise ValueError(method)
 with LOCK,torch.enable_grad():
  x=x.detach().requires_grad_(True)
  sync(x);start=perf_counter();delta=np.nan
  if method==METHODS[2]:
   if not 2<=steps<=64:raise ValueError('Steps')
   a,d=IntegratedGradients(net).attribute(x,baselines=torch.zeros_like(x) if baseline is None else baseline.detach(),target=i,n_steps=steps,internal_batch_size=1,return_convergence_delta=True)
   delta=float(d.detach().item())
   if not np.isfinite(delta):raise ValueError('Nonfinite delta')
  else:
   # Final spatial features after ReLU, before global average pooling
   features=net.features(x).relu()
   z=net.classifier(features.mean((2,3)))[0,i]
   g=torch.autograd.grad(z,features)[0]
   v=features.detach()
   if method==METHODS[0]:w=g.mean((2,3),keepdim=True)
   else:
    denom=2*g.square()+v.sum((2,3),keepdim=True)*g.pow(3)
    alpha=torch.where(g==0,0.,g.square()/(denom+1e-6))
    w=(alpha*g.relu()).sum((2,3),keepdim=True)
   a=F.interpolate((w*v).sum(1,keepdim=True).relu(),size=(224,224),mode='bilinear',align_corners=False)
  sync(x)
  result=a.detach().cpu().numpy()[0,0].copy()
  if not np.isfinite(result).all():raise ValueError('Nonfinite attribution')
  return result,perf_counter()-start,delta
