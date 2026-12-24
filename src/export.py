import json,zipfile
from io import BytesIO
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from .model_loader import ROOT,ID,SHA
from .explain import METHODS

DISCLAIMER='Educational research only. Scores are uncalibrated. Maps do not establish pathology or location.'
FILES='classification_metrics macro classification_curves verified deletion_means insertion_means statistical_summary paired_differences stability_strata random_summary ig_summary'.split()
def archive():
 b=BytesIO()
 with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
  for name in ['evaluation_manifest.json','environment.json','reports/research.pdf',*['tables/'+s+'.csv' for s in FILES]]:
   p=ROOT/'results'/name
   if p.is_file() and p.resolve()==p:z.write(p,name)
 return b.getvalue()

def report(meta,scores,comparison):
 b=BytesIO();c=Canvas(b,pagesize=(610,850))
 c.setTitle('XRayInsight AI | Computational analysis')
 def line(t,y,size=10,bold=False):
  c.setFont('Helvetica-Bold' if bold else 'Helvetica',size);c.drawString(30,y,str(t))
 c.setFillColorRGB(.055,.15,.23);c.rect(0,765,610,85,fill=1,stroke=0)
 c.setFillColorRGB(1,1,1);line('XRayInsight AI    /    Research analysis',808,19,True)
 line(meta['id']+'    |    '+meta['date']+'    |    Palwisha Mirani',781)
 c.setFillColorRGB(.04,.2,.28)
 line(ID+'    /    Raw logits explained, sigmoid scores displayed',736,12,True)
 line('SHA-256   '+SHA,718,9)
 g=meta['geometry']
 line(f"Source {g['width']} x {g['height']} px. Centre square {g['side']} at ({g['left']}, {g['top']}). Resize to 224 x 224. Scale [-1024,1024].",699)
 line('Target    '+meta['target']+'     /     Inference %.3f s'%meta['inference'],670,13,True)
 for j,(n,v) in enumerate(sorted(scores.items(),key=lambda x:-x[1])):line(f'{n}     {v:.6f}',650-j*14)
 c.drawImage(ImageReader(BytesIO(comparison)),25,297,560,186,preserveAspectRatio=True)
 for j,(n,tip) in enumerate(zip(METHODS,['Mean logit gradients weight spatial channels.','Positive gradients receive local squared-gradient weights.',f"Signed input contributions from zero, {meta['steps']} steps. Only positive values shown."])):
  line(n+'   %.3f s'%meta['times'][n],266-j*48,11,True);line(tip,249-j*48)
 line('IG completeness residual    %.5f'%meta['delta'],115)
 line('The centre crop may exclude anatomy. Model response and heatmaps can reflect acquisition artefacts.',80)
 line(DISCLAIMER,56,10,True);c.save()
 return b.getvalue()
