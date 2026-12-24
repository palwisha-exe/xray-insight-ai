import numpy as np,torch
from skimage.metrics import structural_similarity
from .explain import predict

def evidence(a):
 p=np.maximum(a.astype(float),0)
 if not np.isfinite(p).all() or np.ptp(p)<=0:return None
 return p

def order(p):
 return np.argsort(-p.reshape(7,32,7,32).mean((1,3)).ravel(),kind='stable')

def curve(net,x,t,base,idx):
 vals=[]
 for k in range(0,50,7):
  mask=np.zeros(49,bool);mask[idx[:k]]=True
  mask=torch.tensor(mask.reshape(7,7).repeat(32,0).repeat(32,1),device=x.device)
  vals.append([predict(net,torch.where(mask,a,b))[0][t] for a,b in [(base,x),(x,base)]])
 return np.array(vals).T

def similarity(a,b):
 p,q=evidence(a),evidence(b)
 if p is None or q is None:return dict(r=np.nan,iou=np.nan,ssim=np.nan)
 u,v=set(order(p)[:10]),set(order(q)[:10])
 return dict(r=np.corrcoef(p.ravel(),q.ravel())[0,1],iou=len(u&v)/len(u|v),ssim=structural_similarity(p/p.max(),q/q.max(),data_range=1))

def local(p,boxes):
 yy,xx=(np.indices(p.shape)+.5)*1024/224
 m=np.zeros(p.shape,bool)
 for x,y,w,h in boxes:
  if w<=0 or h<=0:raise ValueError('Box')
  m|=(xx>=x)&(xx<x+w)&(yy>=y)&(yy<y+h)
 if not m.any():raise ValueError('Outside image')
 top=np.zeros(p.size,bool);top[np.argsort(-p.ravel(),kind='stable')[:round(.2*p.size)]]=True
 top=top.reshape(p.shape)
 return dict(area=m.mean(),hit=int(m.flat[np.argmax(p)]),energy=p[m].sum()/p.sum(),overlap=(m&top).sum()/(m|top).sum())
