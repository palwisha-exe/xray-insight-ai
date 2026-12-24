from io import BytesIO
import zipfile
import numpy as np,pandas as pd,pytest,torch
from PIL import Image
from pydicom.dataset import FileDataset,FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian,SecondaryCaptureImageStorage,generate_uid
from pypdf import PdfReader
from src.model_loader import ROOT,load,verify,download,LABELS,SHARED,INFO
from src.imaging import load_image
from src.explain import explain,predict,METHODS
from src.visual import scale,render
from src.xai_metrics import evidence,similarity,local,order
from src import export
from experiments.summarize import classification,stats,read
from streamlit.testing.v1 import AppTest

def img(fmt='PNG',dtype='uint8',rgb=False):
 a=(np.arange(80*101).reshape(80,101)%255).astype(dtype)
 if rgb:a=np.repeat(a[...,None],3,axis=-1)
 b=BytesIO();Image.fromarray(a).save(b,format=fmt);return b.getvalue()

@pytest.mark.parametrize('fmt',['PNG','JPEG','TIFF'])
@pytest.mark.parametrize('rgb',[True,False])
def test_image(fmt,rgb):
 f=load_image(img(fmt,rgb=rgb));assert f.raw.ndim==2+rgb
 assert f.gray.shape==(80,101)
 assert f.tensor().shape==(1,1,224,224)
 assert f.tensor().abs().max()<=1024.01

@pytest.mark.parametrize('fmt',['PNG','TIFF'])
def test_depth(fmt):
 f=load_image(img(fmt,'uint16'));assert f.raw.itemsize==2 and f.peak==65535

@pytest.mark.parametrize('b',[b'',b'x',b'x'*128+b'DICM',b'x'*(21*1024**2)])
def test_invalid(b):
 with pytest.raises(ValueError):load_image(b)

def dicom(photo='MONOCHROME1',frames=1,burn='NO'):
 meta=FileMetaDataset();meta.TransferSyntaxUID=ExplicitVRLittleEndian
 meta.MediaStorageSOPClassUID=SecondaryCaptureImageStorage;meta.MediaStorageSOPInstanceUID=generate_uid()
 d=FileDataset(None,{},file_meta=meta,preamble=bytes(128));d.PatientName='Fixture^Private'
 d.Rows=d.Columns=64;d.SamplesPerPixel=1;d.BitsStored=12;d.BitsAllocated=16;d.HighBit=11
 d.PixelRepresentation=1;d.PhotometricInterpretation=photo;d.NumberOfFrames=frames
 d.BurnedInAnnotation=burn;d.RescaleSlope=2;d.RescaleIntercept=-15
 d.PixelData=np.arange(-2048,2048,dtype='<i2').tobytes()*frames
 b=BytesIO();d.save_as(b,enforce_file_format=True);return b.getvalue()
def test_dicom():
 a,b=[load_image(dicom(p)) for p in ['MONOCHROME1','MONOCHROME2']]
 assert a.raw.min()==-2048 and a.raw.max()==2047
 assert b.gray.max()==4095 and b.gray.min()==0 and np.all(a.gray+b.gray==4095)
 assert 'Private' not in repr(a)
@pytest.mark.parametrize('kw',[dict(frames=2),dict(photo='RGB'),dict(burn='YES')])
def test_dicom_reject(kw):
 with pytest.raises(ValueError):load_image(dicom(**kw))

def test_coordinate():
 f=load_image(img());z=f.restore(np.ones((224,224),np.float32))
 assert np.isnan(z[:,:10]).all() and np.isnan(z[:,90:]).all() and np.all(z[:,10:90]==1)

@pytest.fixture(scope='module')
def net():return load()
@pytest.fixture(scope='module')
def x():return load_image((ROOT/'assets/sample.jpeg').read_bytes()).tensor()

def test_hash(tmp_path):
 p=tmp_path/'bad';p.write_bytes(b'bad')
 with pytest.raises(ValueError):verify(p,'0'*64)
def test_missing(monkeypatch,tmp_path):
 import requests
 def fail(*a,**kw):raise requests.ConnectionError()
 monkeypatch.setattr(requests,'get',fail)
 with pytest.raises(requests.ConnectionError):download('bad',tmp_path/'weights','')
 assert not list(tmp_path.iterdir())
def test_real_model(net,x):
 assert not net.training and next(net.parameters()).device.type=='cpu'
 assert sum(p.numel() for p in net.parameters())==6966034
 assert len(LABELS)==11 and '' not in LABELS and len(SHARED)==7
 scores,_=predict(net,x);assert scores==predict(net,x)[0]
 z=net(x);assert z.shape==(1,18)
 for n,i in LABELS.items():assert scores[n]==z[0,i].sigmoid().item()
 assert net.op_threshs is None and not net.apply_sigmoid
@pytest.mark.parametrize('v',[np.inf,np.nan])
def test_nan(net,x,v):
 with pytest.raises(ValueError):predict(net,x*v)
 assert evidence(np.full((224,224),v)) is None
@pytest.mark.parametrize('m',METHODS)
def test_real_gradients(net,x,m):
 z,dt,d=explain(net,x,'Effusion',m)
 assert dt>0 and z.shape==(224,224) and np.isfinite(z).all() and np.ptp(z)>0
 if m==METHODS[-1]:
  assert z.min()<0<z.max()
  assert abs(z.sum()-(net(x)[0,7]-net(torch.zeros_like(x))[0,7]).item()-d)<1e-4
 else:assert z.min()>=0
 assert not any(p.grad is not None for p in net.parameters())
 assert not any(a._forward_hooks for a in net.modules())
def test_target(net,x):
 with pytest.raises(KeyError):explain(net,x,'Mass',METHODS[0])
 assert not np.allclose(explain(net,x,'Effusion',METHODS[0])[0],explain(net,x,'Edema',METHODS[0])[0])
def test_constant():
 a=np.zeros((224,224));assert evidence(a) is None and not scale(a).any()
 assert np.isnan(similarity(a,a)['r'])
def test_box():
 p=np.zeros((224,224));p[:112,:112]=1
 d=local(p,[[0,0,512,512]]);assert d['hit']==d['energy']==1 and d['area']==.25
 assert similarity(p,p)['iou']==1 and order(p)[0]==0
def test_known():
 d=pd.DataFrame(dict(ref=[0,0,1,1,-1,np.nan],score=[0,.1,.5,1,.7,.8],threshold=.4))
 r,_=classification(d);assert r['AUROC']==r['AP']==r['F1']==1 and r['missing']==r['uncertain']==1
 assert np.isnan(classification(d.iloc[:2])[0]['AUROC'])
 assert stats([1,2,3])['sd']==1
@pytest.mark.parametrize('kind',['deletion','insertion'])
def test_curves(kind):
 means=read(kind+'_means')
 for m,g in means.query("baseline=='blur'").groupby('method'):
  auc=np.trapezoid(g.score,g.fraction)
  ref=read('statistical_summary').query('metric==@kind and method==@m')
  assert np.isclose(auc,ref['mean'].item())
 if not (ROOT/'results/tables/auc.csv').exists():return
 d=read(kind+'_results');a=read('auc')
 for (i,b,m),g in d.groupby(['pair','baseline','method']):
  v=g.score.values
  assert len(v)==8
  assert np.isclose((v[1:-1].sum()+(v[0]+v[-1])/2)/7,a[(a.metric==kind)&(a.method==m)&(a.pair==i)&(a.baseline==b)].value.item())
 assert len(d[d.method=='Random'])==33*8
def test_export(x):
 maps={m:np.ones((224,224)) for m in METHODS}
 png=render(x.numpy()[0,0],maps,'Effusion')
 meta=dict(id='demo',date='UTC',target='Effusion',steps=16,delta=0,inference=.1,times=dict.fromkeys(METHODS,.1),geometry=load_image(img()).transform())
 b=export.report(meta,{'Effusion':.1},png)
 assert 'Effusion' in PdfReader(BytesIO(b)).pages[0].extract_text()
 assert Image.open(BytesIO(png)).info['dpi'][0]>299
def test_zip(tmp_path,monkeypatch):
 monkeypatch.setattr(export,'ROOT',tmp_path)
 p=tmp_path/'results/tables';p.mkdir(parents=True);(p/'private.csv').write_text('hidden')
 (p/'auc.csv').symlink_to(p/'private.csv')
 assert not zipfile.ZipFile(BytesIO(export.archive())).namelist()

def test_ui():
 a=AppTest.from_file('../app.py',default_timeout=120).run()
 def ok():
  assert not a.exception and not a.error
 def click(label):
  next(b for b in a.button if b.label==label).click().run();ok()
 ok();click('Load Sample Image');click('Run Analysis')
 for i,n in enumerate(a.sidebar.radio[0].options):
  a.sidebar.radio[0].set_value(n).run();ok()
  if i==2:click('Generate Explanation')
  if i==3:assert len(a.session_state.bundle[0])==3
 click('Reset image');assert 'frame' not in a.session_state and 'bundle' not in a.session_state

def test_no_private_records_in_study_download():
 with zipfile.ZipFile(BytesIO(export.archive())) as z:
  assert 'tables/classification_metrics.csv' in z.namelist()
  for f in z.namelist():
   if f.endswith('.csv'):
    assert not {'case','pair','pid','patient_id','ref','target'} & set(pd.read_csv(z.open(f)).columns)

def test_control_direction():
 from src.xai_metrics import curve
 class Probe(torch.nn.Module):
  def forward(self,x):
   return x[:,:,:32,:32].mean().expand(1,18)
 x=torch.zeros(1,1,224,224)
 x[:,:,:32,:32]=2
 signal=x[0,0].numpy().copy()
 signal[65,65]=-1e6
 idx=order(evidence(signal))
 assert idx[0]==0
 de,ins=curve(Probe(),x,SHARED[0],torch.zeros_like(x),idx)
 assert de[0]==ins[-1] and ins[0]==de[-1]==0.5
 assert np.all(de[1:]==0.5) and np.all(ins[1:]==de[0])
