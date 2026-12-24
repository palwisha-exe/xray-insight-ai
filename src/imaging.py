import io
from dataclasses import dataclass
import cv2,numpy as np,torch,pydicom
from PIL import Image
from skimage.transform import resize
import torchxrayvision as xrv
cv2.setNumThreads(1)
@dataclass
class Frame:
 raw:np.ndarray
 gray:np.ndarray
 peak:int
 kind:str
 def transform(self):
  h,w=self.gray.shape
  n=min(w,h)
  return dict(height=h,width=w,left=w//2-n//2,top=h//2-n//2,side=n,output=224)
 def tensor(self):
  a=xrv.utils.normalize(self.gray,self.peak)[None]
  t=xrv.datasets.XRayResizer(224)(xrv.datasets.XRayCenterCrop()(a))
  if not np.isfinite(t).all():raise ValueError('Invalid input')
  return torch.from_numpy(t[None])
 def restore(self,a):
  g=self.transform();n=g['side'];y=g['top'];x=g['left']
  z=np.full(self.gray.shape,np.nan,np.float32)
  z[y:y+n,x:x+n]=cv2.resize(a,(n,n),interpolation=cv2.INTER_LINEAR)
  return z

def size(h,w):
 if min(h,w)<64 or max(h,w)>4096 or h*w>9000000:raise ValueError

def decode(blob):
 if not 0<len(blob)<=20*1024**2:raise ValueError
 if blob[128:132]==b'DICM':
  d=pydicom.dcmread(io.BytesIO(blob),specific_tags='PixelData Rows Columns SamplesPerPixel BitsStored BitsAllocated PixelRepresentation HighBit NumberOfFrames PhotometricInterpretation RescaleSlope RescaleIntercept BurnedInAnnotation ModalityLUTSequence PresentationLUTShape PixelPaddingValue'.split())
  size(d.Rows,d.Columns)
  if (d.file_meta.TransferSyntaxUID not in [pydicom.uid.ExplicitVRLittleEndian,pydicom.uid.ImplicitVRLittleEndian] or d.BitsAllocated not in [8,16] or not 1<=d.BitsStored<=d.BitsAllocated or d.SamplesPerPixel!=1 or d.PhotometricInterpretation not in ['MONOCHROME1','MONOCHROME2'] or int(d.get('NumberOfFrames',1))!=1 or d.get('BurnedInAnnotation')=='YES' or any(k in d for k in ['ModalityLUTSequence','PixelPaddingValue']) or d.get('PresentationLUTShape','IDENTITY')!='IDENTITY' or len(d.PixelData)!=((d.Rows*d.Columns*d.BitsAllocated//8+1)//2)*2):raise ValueError
  raw=d.pixel_array.copy()
  slope=float(d.get('RescaleSlope',1));off=float(d.get('RescaleIntercept',0))
  if not slope or not np.isfinite([slope,off]).all():raise ValueError
  peak=2**d.BitsStored-1;lo=-(2**(d.BitsStored-1)) if d.PixelRepresentation else 0
  limits=sorted([lo*slope+off,(lo+peak)*slope+off])
  gray=(raw.astype(float)*slope+off-limits[0])*peak/(limits[1]-limits[0])
  if d.PhotometricInterpretation=='MONOCHROME1':gray=peak-gray
  return Frame(raw,gray.clip(0,peak),peak,str(d.PhotometricInterpretation))
 with Image.open(io.BytesIO(blob),formats=['PNG','JPEG','TIFF']) as im:
  size(*im.size)
  if im.n_frames!=1 if hasattr(im,'n_frames') else False:raise ValueError
  if im.mode not in ['RGB','L','I;16','I;16B']:raise ValueError
  if im.mode=='RGB' and ((im.format=='PNG' and blob[24]!=8) or (im.format=='TIFF' and max(im.tag_v2[258])>8)):raise ValueError
  raw=np.array(im)
  gray=raw if raw.ndim==2 else cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY)
  return Frame(raw,gray,int(np.iinfo(raw.dtype).max),im.format)

def load_image(blob):
 try:
  f=decode(blob)
  if not np.isfinite(f.gray).all() or not np.ptp(f.gray):raise ValueError
  return f
 except Exception:raise ValueError('Unsupported, corrupt, constant or oversized image. Use one grayscale or RGB frame, 64–4096 pixels per side, up to 9 MP and 20 MB.') from None
