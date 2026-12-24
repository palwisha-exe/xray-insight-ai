from io import BytesIO
from threading import RLock
import numpy as np
from PIL import Image
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from .explain import METHODS
LOCK=RLock()

def unit(a):
 a=np.asarray(a,float)
 return (a-a.min())/np.ptp(a) if np.ptp(a) else np.zeros_like(a)
def scale(a,signed=False):
 if signed:
  v=np.abs(a).max()
  return a/v if v else a*0
 p=a.clip(0)
 return p/p.max() if p.max() else p
def overlay(gray,a,alpha=.55,signed=False):
 s=scale(a,signed)
 rgb=colormaps['RdBu_r' if signed else 'magma']((1+s)/2 if signed else s)[...,:3]
 w=alpha*np.abs(s[...,None])
 return ((1-w)*gray[...,None]+w*rgb).clip(0,1)

def figure(w,h):
 f=Figure(figsize=(w,h),layout='constrained');FigureCanvasAgg(f)
 return f

def render(gray,maps,target):
 with LOCK:
  f=figure(11,3.6)
  axes=f.subplots(1,4)
  for ax,n in zip(axes,['Input',*METHODS]):
   ax.axis('off');ax.set_title(n,fontsize=11)
   ax.imshow(gray if n=='Input' else overlay(gray,maps[n],.78),cmap='gray',vmin=0,vmax=1)
  f.suptitle(target+'   /   Positive attribution on model grid',fontsize=14)
  from matplotlib.cm import ScalarMappable
  f.colorbar(ScalarMappable(cmap='magma'),ax=list(axes),orientation='horizontal',shrink=.55,label='Relative positive signal · independent peaks · opacity weighted')
  b=BytesIO();f.savefig(b,format='png',dpi=300);f.clear()
  return b.getvalue()
