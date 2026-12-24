from src.model_loader import ROOT,load
from src.imaging import load_image
from src.visual import figure,overlay,scale
from src.explain import predict,explain,METHODS
from .summarize import read
from matplotlib.cm import ScalarMappable
import numpy as np
from PIL import Image
F=ROOT/'results/figures'
colors=['#086c75','#b54824','#604188','#667785']
def build():
 net=load()
 captions=[]
 def save(i,f,c):
  for ext in ['png','pdf']:f.savefig(F/f'figure-{i:02}.{ext}',dpi=300)
  captions.append(f'Figure {i}. '+c);f.clear()
 def diagram(i,lines,c):
  f=figure(10,2.2);ax=f.subplots();ax.axis('off')
  for j,txt in enumerate(lines):
   x=(j+.5)/len(lines)
   ax.text(x,.5,txt,ha='center',va='center',color='white',fontsize=10,linespacing=1.45,bbox=dict(boxstyle='round,pad=.8',facecolor=['#123149','#086b71'][j%2],edgecolor='none'))
   if j:ax.text(j/len(lines),.5,'→',ha='center',va='center',fontsize=15)
  save(i,f,c)
 diagram(1,['NIH shard\n2,560 images','Select\n162 patients','Score\n7 shared tags','Explain\n30 pairs','Compare\n15 boxed'], 'Study design. XAI sampling is separate, with one image per patient per cohort.')
 blocks=[len(getattr(net.features,'denseblock'+str(i))) for i in range(1,5)]
 diagram(2,['Input\n1 × 224 × 224','Stem\nConv + pool','Dense blocks\n'+' / '.join(map(str,blocks)),'ReLU + GAP\n1024 features','Linear · 18\n11 named'], 'DenseNet-121. Three transition layers separate the four blocks.')
 frame=load_image((ROOT/'assets/sample.jpeg').read_bytes());x=frame.tensor()
 a=frame.gray/255;g=frame.transform();im=(x.numpy()[0,0]+1024)/2048
 def panels(n,items,c,bar=None):
  f=figure(3*len(items),3.8)
  axes=f.subplots(1,len(items),squeeze=False).ravel()
  for ax,(name,y) in zip(axes,items):
   ax.imshow(y,cmap='gray',vmin=0,vmax=1);ax.set_title(name,fontsize=10);ax.axis('off')
  if bar:
   signed=bar=='signed'
   from matplotlib.colors import Normalize
   f.colorbar(ScalarMappable(norm=Normalize(-1 if signed else 0,1),cmap='RdBu_r' if signed else 'magma'),ax=list(axes),orientation='horizontal',shrink=.62,label='Relative signed contribution' if signed else 'Relative positive evidence')
  save(n,f,c)
 panels(3,[('Full PA field',a),('Centre square',a[g['top']:g['top']+g['side']]),('224 × 224',im)],'CC0 demonstration only. Image by Mikael Häggström. Grey values displayed on the unit interval.')
 scores,_=predict(net,x)
 f=figure(8,4);ax=f.subplots();names=sorted(scores,key=scores.get)
 ax.barh(names,[scores[k] for k in names],color=colors[0]);ax.set_xlabel('Sigmoid score · uncalibrated');ax.set_xlim(0,1)
 save(4,f,'Demo sample only. No diagnostic threshold.')
 maps={m:explain(net,x,'Effusion',m)[0] for m in METHODS}
 from matplotlib import colormaps
 for i,(m,z) in enumerate(maps.items(),5):
  if i==7:
   panels(i,[('Signed IG',colormaps['RdBu_r'](.5+.5*scale(z,True))),('Signed overlay',overlay(im,z,.9,True))],'Effusion logit, 16 steps from zero. Blue is negative and red is positive.','signed')
  else:panels(i,[(m,colormaps['magma'](scale(z))),('Overlay',overlay(im,z,.9))],'Effusion logit. Peak-normalised positive evidence and intensity-weighted overlay.','positive')
 panels(8,[('Model input',im)]+[(m,overlay(im,z,.88)) for m,z in maps.items()],'CC0 demo. Independent positive scales. Overlays fade with evidence strength.','positive')
 for i,k in enumerate(['deletion','insertion'],9):
  f=figure(7,4);ax=f.subplots()
  d=read(k+'_results')
  for m,col in zip([*METHODS,'Random'],colors):
   z=d[(d.method==m)&(d.baseline=='blur')].groupby('fraction').score.mean()
   ax.plot(z.index,z.values,'o--' if m=='Random' else 'o-',color=col,label=m)
  ax.legend(fontsize=8);ax.set_xlabel('Fraction '+('replaced by blur' if i==9 else 'restored from blur'));ax.set_ylabel('Mean target sigmoid score')
  save(i,f,k.title()+' over 30 matched pairs. Perturbations can change the input distribution.')
 for i,metric,ylabel in [(11,'r','Pearson r'),(12,'explanation','Explanation time (s)'),(15,'energy','Positive energy share')]:
  f=figure(7,4);ax=f.subplots()
  d=read({11:'stability_results',12:'computational_performance',15:'localisation_results'}[i])
  if i==11:d=d.groupby(['method','pair']).r.mean().reset_index()
  v=[d[d.method==m][metric].to_numpy() for m in METHODS]
  ax.boxplot(v,tick_labels=METHODS,showfliers=False)
  for j,y in enumerate(v):ax.scatter(np.full(len(y),j+1)+np.linspace(-.09,.09,len(y)),y,s=13,color=colors[j])
  if i==15:ax.axhline(d.area.mean(),ls='--',label='Mean box area',color=colors[3]);ax.legend()
  ax.set_ylabel(ylabel)
  save(i,f,{11:'Mean across three changes per pair. Positive maps only.',12:'CPU seconds after warm-up, excluding loading.',15:'Energy inside box unions for 15 pairs. Area is a uniform-energy comparator.'}[i])
 for i,k in enumerate(['ROC','PR'],13):
  d=read('classification_curves');f=figure(8,4.5);ax=f.subplots()
  for label,z in d[d.kind==k].groupby('label'):ax.plot(z.x,z.y,label=label,drawstyle='default' if k=='ROC' else 'steps-post')
  ax.legend(loc='center left',bbox_to_anchor=(1,0.5),fontsize=9);ax.set(xlim=(0,1),ylim=(0,1.01),xlabel='False positive rate' if i==13 else 'Recall',ylabel='Sensitivity' if i==13 else 'Precision')
  save(i,f,k+' by weak label. Edema has only two positives.')
 f=figure(8,4);ax=f.subplots();d=read('xai_raw_results').dropna(subset=['delta'])
 ax.bar(d.pair,abs(d.delta),color=colors[1],label='16 steps')
 z=read('convergence');ax.scatter(z.pair,z.delta64.abs(),color=colors[0],label='64 steps · selected worst three');ax.legend();ax.set(xlabel='Pair index',ylabel='Absolute IG residual (logit units)')
 save(16,f,'Completeness failures and post hoc sensitivity. Primary scores retain 16 steps.')
 (F/'captions.txt').write_text('\n'.join(sorted(captions,key=lambda x:int(x.split('.')[0].split()[1]))))
if __name__=='__main__':build()
