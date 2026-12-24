from pathlib import Path
import hashlib,tempfile,threading
import requests,torch,pickle,collections,types
from torch import nn
import torchxrayvision as xrv
ROOT=Path(__file__).resolve().parents[1]
TABLE=ROOT/'results/tables'
ID='densenet121-res224-chex'
INFO=xrv.models.model_urls[ID]
SHA='1a914ae802170187a4852e594708206c12468eeeefd66aa4e8e26141649d61a4'
LABELS={n:i for i,n in enumerate(INFO['labels']) if n}
SHARED=list(LABELS)[:7]
LOCK=threading.RLock()
torch.set_num_threads(2)

def download(url,path,digest):
 path.parent.mkdir(exist_ok=True,parents=True)
 if not path.exists():
  with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
   tmp=Path(f.name)
   try:
    with requests.get(url,stream=True,timeout=90) as r:
     r.raise_for_status()
     for b in r.iter_content(1048576):f.write(b)
    f.flush()
    verify(tmp,digest)
    tmp.replace(path)
   finally:tmp.unlink(missing_ok=True)
 verify(path,digest)
 return path

def verify(path,digest):
 with path.open('rb') as f:
  if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('Unexpected file checksum')

def load(device='cpu'):
 with LOCK:
  path=download(INFO['weights_url'],ROOT/'models/chex.pt',SHA)
  m=xrv.models
  # Official v1 full-module pickle includes legacy module persistent IDs.
  allowed=[m.DenseNet,m._DenseBlock,m._DenseLayer,m._Transition,nn.Linear,nn.Conv2d,nn.BatchNorm2d,nn.ReLU,nn.Sequential,nn.MaxPool2d,nn.AvgPool2d,collections.OrderedDict,torch._utils._rebuild_tensor_v2,torch._utils._rebuild_parameter,torch.FloatStorage,torch.LongStorage]
  names={(c.__module__,c.__name__):c for c in allowed}
  class Restricted(pickle.Unpickler):
   def find_class(self,module,name):
    if (module,name) not in names:raise pickle.UnpicklingError('Unapproved global')
    return names[module,name]
  def read(f,**kw):return Restricted(f,**kw).load()
  reader=types.SimpleNamespace(__name__='restricted_reader',Unpickler=Restricted,load=read)
  saved=torch.load(path,map_location='cpu',weights_only=False,pickle_module=reader)
  net=m.DenseNet(weights=None)
  net.load_state_dict(saved.state_dict(),strict=True)
  return net.eval().requires_grad_(False).to(device)

if __name__=='__main__':
 net=load()
 print(sum(p.numel() for p in net.parameters()),net(torch.zeros(1,1,224,224)).shape)
