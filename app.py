import os,json,uuid
from datetime import datetime,timezone
from importlib.metadata import version
import numpy as np,pandas as pd,plotly.express as px,plotly.graph_objects as go,streamlit as st
from PIL import Image
from src.model_loader import ROOT,ID,LABELS,TABLE,SHA,load
from src.imaging import load_image
from src.explain import predict,explain,METHODS
from src.visual import render,scale,overlay
from src.export import DISCLAIMER,FILES,report,archive

st.set_page_config(page_title='XRayInsight AI · Research workspace',layout='wide',page_icon=':material/radiology:')
st.markdown("""<style>
.block-container{max-width:1370px;padding:3rem 4.5% 5rem}
[data-testid=stSidebar]{border-right:1px solid #dce6eb}
[data-testid=stSidebar] label{padding:.25rem .45rem;border-radius:6px}
[data-testid=stSidebar] label:has(input:checked){background:#ccede9;color:#045759}
h1,h2,h3{letter-spacing:-.034em}
.brand{font-size:25px;letter-spacing:-1px;font-weight:780;color:#102940}
.brand b{color:#017977}
.k{color:#046a69;letter-spacing:.13em;text-transform:uppercase;font-size:12px;font-weight:700}
.hero{color:white;background:#10293e;border-radius:12px;padding:clamp(24px,3.4vw,52px);margin-bottom:16px}
.hero h1{color:white;font-size:clamp(2rem,3.6vw,3.8rem);line-height:1.06;letter-spacing:-.045em;margin:12px 0}
.hero .k{color:#80ded9}
.hero p{color:#deebf4;line-height:1.55;margin-bottom:0}
[data-testid=stImage] img{border-radius:7px}
[data-testid=stMetric]{padding:14px;background:#f1f6f8;border-radius:8px}
@media(max-width:750px){.block-container{padding-top:4rem}}
</style>""",unsafe_allow_html=True)
P=['Overview','X-ray Workspace','AI Prediction Analysis','Explainability Studio','Comparative XAI Analysis','Classification Evaluation','Research Experiments','Reports and Export','Model Architecture','Methodology and About']
s=st.session_state
local=os.getenv('XRAY_LOCAL')=='1'
sample=ROOT/'assets/sample.jpeg'
@st.cache_resource
def model():return load()
def read(name):return pd.read_csv(TABLE/(name+'.csv'))
def doc(name):st.markdown((ROOT/'docs'/(name+'.md')).read_text())
def navigate(i):s.page=P[i]
def jump(label,i):st.button(label,on_click=navigate,args=(i,),width='stretch')
def memory_check(stage):
 try:
  from pathlib import Path
  rows=Path('/proc/self/status').read_text().splitlines()
  print('XRI-RSS',stage,*(line for line in rows if line.startswith(('VmRSS:', 'VmHWM:'))),flush=True)
 except OSError:
  pass
memory_check('rerun')
def release_buffers():
 # The renderer creates cyclic references. Free unused arenas on Linux
 # without clearing the shared model or other sessions' active results.
 import gc, sys
 gc.collect()
 if sys.platform == 'linux':
  import ctypes
  try:
   trim=ctypes.CDLL(None).malloc_trim
  except (AttributeError, OSError):
   return
  trim.argtypes=[ctypes.c_size_t]
  trim.restype=ctypes.c_int
  trim(0)

def reset():
 had_image='frame' in s
 for k in ['frame','scores','bundle','target','source','dt','date','ident']:s.pop(k,None)
 s.rev=s.get('rev',0)+1
 if had_image:release_buffers()
def install(f,name):
 reset();s.frame=f;s.source=name;s.ident=uuid.uuid4().hex[:10]
def demo():
 install(load_image(sample.read_bytes()),'CC0 · PA sample');navigate(1)
def download(label,data,name,mime):st.download_button(label,data,name,mime,on_click='ignore')
def chart(fig):
 fig.update_layout(template='plotly_white',margin=dict(t=32,b=38,l=45,r=25),legend=dict(orientation='h',y=-.23))
 st.plotly_chart(fig,width='stretch')
def picture(i):
 p=ROOT/f'results/figures/figure-{i:02}.png'
 if p.exists():st.image(str(p),width='stretch')
def history():
 if not (TABLE/'statistical_summary.csv').exists():
  st.info('Study tables unavailable. See the reproduction guide.');st.stop()
 return read('statistical_summary')
def run():
 try:
  with st.spinner('Checking the checkpoint and processing one image…'):
   s.scores,s.dt=predict(model(),s.frame.tensor())
  memory_check('prediction')
  s.date=datetime.now(timezone.utc).isoformat(timespec='seconds')
  s.target=max(s.scores,key=s.scores.get);s.pop('bundle',None)
 except Exception:st.error('Model unavailable. Check network or local weight integrity and retry.');st.stop()
def generate(target,steps):
 try:
  x=s.frame.tensor()
  with st.spinner('Computing gradients and integrating one step at a time…'):
   results={m:explain(model(),x,target,m,steps) for m in METHODS}
  maps={m:r[0] for m,r in results.items()}
  meta=dict(id=s.ident,date=s.date,model=ID,sha256=SHA,geometry=s.frame.transform(),inference=s.dt,steps=steps,target=target,times={m:r[1] for m,r in results.items()},delta=results[METHODS[-1]][2])
  s.bundle=(maps,meta,render((x.numpy()[0,0]+1024)/2048,maps,target))
  release_buffers()
  memory_check('explanation')
  s.target=target
 except Exception:st.error('Explanation failed. Check the verified checkpoint or reduce integration steps.');st.stop()
with st.sidebar:
 st.markdown('<div class="brand">XRayInsight <b>AI</b></div>',unsafe_allow_html=True)
 st.caption('Chest radiograph research')
 page=st.radio('Workspace',P,key='page',label_visibility='collapsed')
 st.divider();st.caption('ACTIVE INPUT');st.write(s.get('source','No image selected'))
 st.button('Reset image',on_click=reset,width='stretch')
 st.caption('DenseNet-121 · CheXpert · CPU')
 st.caption('Research use only · No diagnosis')
i=P.index(page)
st.markdown(f'<div class="k">Imaging research &nbsp; / &nbsp; {i+1:02} &nbsp; · &nbsp; XRayInsight AI</div>',unsafe_allow_html=True)
if not i:
 a,b=st.columns([1.55,1])
 with a:
  st.markdown("""<div class="hero"><div class="k">Explainable AI &nbsp; / &nbsp; Chest radiographs</div><h1>What shapes a<br>model’s score?</h1><p>Explore how a pretrained DenseNet responds to a chest radiograph. Compare three explanations and test whether their highest-ranked regions influence the same finding.</p></div>""",unsafe_allow_html=True)
  st.button('Load Sample Image',on_click=demo,type='primary',width='stretch')
  u,v=st.columns(2)
  with u:jump('Open Workspace',1)
  with v:jump('Research Results',6)
 with b:st.image(str(sample),caption='PA radiograph · Mikael Häggström · CC0',width='stretch')
 st.caption(DISCLAIMER)
 if (ROOT/'results/evaluation_manifest.json').exists():
  counts=json.loads((ROOT/'results/evaluation_manifest.json').read_text())
  for col,k,v in zip(st.columns(4),['Supported outputs','Classification images','XAI pairs','Methods'],[len(LABELS),counts['classification'],counts['pairs'],len(METHODS)]):col.metric(k,v)
 st.subheader('From radiograph to evidence')
 st.write('01  Centre crop and normalise   →   02  Score findings   →   03  Explain one logit   →   04  Test matched perturbations')
 st.write('Grad-CAM · Grad-CAM++ · Integrated Gradients')
 st.caption('Palwisha Mirani · Biomedical Engineering Graduate · Mehran University of Engineering and Technology, Pakistan')
 st.stop()
st.title(page)
st.caption(DISCLAIMER)
if i==5:
 if not (TABLE/'classification_metrics.csv').exists():st.info('No reference evaluation available.');st.stop()
 df=read('classification_metrics')
 st.write('NIH ChestX-ray14 · One frontal image per patient. Missing tags count as weak negatives. Scores describe this shard only.')
 macro=read('macro').iloc[0]
 for c,k,v in zip(st.columns(3),['Patients','Macro AUROC','Macro AP'],[int(df.positive.iloc[0]+df.negative.iloc[0]),round(macro.AUROC,3),round(macro.AP,3)]):c.metric(k,v)
 c=read('classification_curves')
 classes=st.multiselect('Findings',df.label.tolist(),df.label.tolist())
 for col,k,l in zip(st.columns(2),['ROC','PR'],[('False positive rate','True positive rate'),('Recall','Precision')]):
  with col:
   fig=px.line(c[(c.kind==k)&c.label.isin(classes)],x='x',y='y',color='label',line_shape='linear' if k=='ROC' else 'hv',title=k,labels={'x':l[0],'y':l[1]})
   fig.update_xaxes(range=[0,1]);fig.update_yaxes(range=[0,1.02]);chart(fig)
 st.dataframe(df,hide_index=True);st.caption('95% patient bootstrap intervals for classes with ≥5 examples on each side. Thresholds are transferred source operating points.')
 row=df.set_index('label').loc[st.selectbox('Confusion matrix · rows reference, columns prediction',df.label)]
 st.table(pd.DataFrame([[int(row.TN),int(row.FP)],[int(row.FN),int(row.TP)]],index=['Negative','Positive'],columns=['Negative','Positive']))
 st.stop()
if i==6:
 st.write('How do three methods differ in faithfulness, stability, box agreement and computational cost?')
 stats=history()
 with st.expander('Study design and cohort'):
  st.json(json.loads((ROOT/'results/evaluation_manifest.json').read_text()));doc('experimental_protocol')
 base=st.radio('Replacement',['blur','zero'],horizontal=True)
 st.caption('Random shows the original single ordering per pair. The additional ten-seed audit appears below. Zero is a three-pair sensitivity check. Missing rankings are excluded. Curves show means across available pairs.')
 for col,k in zip(st.columns(2),['deletion','insertion']):
  d=read(k+'_means');d=d[d.baseline==base].groupby(['method','fraction']).score.mean().reset_index()
  with col:chart(px.line(d,x='fraction',y='score',color='method',title=k.title(),markers=True))
 k=st.selectbox('Summarised measure · primary protocol',stats.metric.unique())
 st.dataframe(stats[stats.metric==k],hide_index=True)
 st.caption('Times in seconds. Intervals are descriptive bootstrap percentiles.')
 for n in ['stability_strata','paired_differences','random_summary','ig_summary']:
  with st.expander(n.replace('_',' ').title()):
   if (TABLE/(n+'.csv')).exists():st.dataframe(read(n),hide_index=True)
   else:st.info('No eligible records.')
 doc('results_and_discussion');doc('sensitivity');st.stop()
if i==8:
 picture(2);doc('model_card');st.write(' · '.join(LABELS));st.code(SHA);st.stop()
if i==9:
 st.write('Palwisha Mirani · Mehran University of Engineering and Technology, Pakistan')
 st.write('Explainable Artificial Intelligence for Chest Radiographs')
 for name in ['project_overview','methodology','mathematical_foundations','explainability_methods','data_provenance','limitations','ethical_considerations','references','user_guide']:
  with st.expander(name.replace('_',' ').title()):doc(name)
 st.json({k:version(k) for k in ['torch','torchvision','torchxrayvision','captum','streamlit','numpy','scikit-image']});st.stop()
if i==7:
 st.subheader('Study materials')
 p=ROOT/'results/reports/research.pdf'
 if p.exists():download('Download research PDF',p.read_bytes(),'research.pdf','application/pdf')
 options=[n for n in FILES if (TABLE/(n+'.csv')).exists()]
 if options:
  n=st.selectbox('Experimental table',options)
  download('Download experimental CSV',(TABLE/(n+'.csv')).read_bytes(),n+'.csv','text/csv')
  download('Download study ZIP',archive(),'study.zip','application/zip')
 st.divider();st.subheader('Session exports')
if i==1:
 st.warning('Hosted uploads travel to a remote server. Never submit private data, personal medical images or identifying labels. Check for burned-in text.')
 st.button('Load Sample Image',on_click=demo)
 if local:
  file=st.file_uploader('Authorised frontal AP or PA only',type=['png','jpeg','jpg','tiff','tif','dcm','dicom'],key='file'+str(s.get('rev',0)))
  if file and st.button('Use uploaded image'):
   try:install(load_image(file.getvalue()),'Local research image')
   except ValueError as e:st.error(str(e));st.stop()
   st.rerun()
 else:st.info('Sample-only mode. Uploads are disabled.')
if 'frame' not in s:
 st.info('Load an authorised frontal radiograph to start.')
 if i!=1:jump('Open Workspace',1)
 st.stop()
f=s.frame
if i in (1,3):gray=f.gray.astype(np.float32)/f.peak
if i==1:
 st.write(f'{f.kind}  ·  {gray.shape[1]} × {gray.shape[0]} px  ·  {f.raw.dtype}  ·  {f.peak.bit_length()} stored bits/channel')
 if f.kind.startswith('MONO'):
  lo,hi=st.slider('Preview range only (%)',0,100,(0,100))
  display=np.clip((gray-lo/100)/max(.01,(hi-lo)/100),0,1)
 else:display=gray
 a,b=st.columns(2)
 a.image(f.raw if f.raw.ndim==3 else display,caption='Source · full field',width='stretch')
 b.image(np.clip((f.tensor().numpy()[0,0]+1024)/2048,0,1),caption='Centre crop · model input 224 × 224',width='stretch')
 st.caption('Crop coordinates in source pixels · '+str(f.transform()))
 if st.button('Run Analysis',type='primary'):run();st.success('Analysis complete. Open the scores below.')
 if 'scores' in s:jump('View model scores',2)
 y,bins=np.histogram(gray,128,range=(0,1))
 chart(px.bar(x=bins[:-1],y=y,labels={'x':'Intensity / full scale','y':'Pixels'},height=300));st.stop()
if 'scores' not in s:
 if st.button('Run Analysis',type='primary'):run()
 else:st.stop()
scores=pd.DataFrame(s.scores.items(),columns=['Finding','Score']).sort_values('Score',ascending=False)
if i==2:
 st.caption(f'{ID}  ·  {s.dt*1000:.1f} ms  ·  one sigmoid per supported logit. A low score cannot rule out a finding.')
 chart(px.bar(scores.sort_values('Score'),x='Score',y='Finding',orientation='h',range_x=[0,1],height=465,color_discrete_sequence=['#007775']))
if i in [2,7]:download('Download prediction CSV',scores.to_csv(index=False),'predictions.csv','text/csv')
if i in [2,3,4]:
 target=st.selectbox('Target finding',list(LABELS),index=list(LABELS).index(s.target),key=f'target{i}_{s.ident}')
 st.write(f'{target} · sigmoid score {s.scores[target]:.5f}')
 steps=st.select_slider('Integration steps',[8,16,32,64],value=s.bundle[1]['steps'] if s.get('bundle') else 16)
 if st.button('Generate Explanation',type='primary'):generate(target,steps)
 if not s.get('bundle') or s.bundle[1]['target']!=target or s.bundle[1]['steps']!=steps:st.stop()
 if i==2:jump('Open Explainability Studio',3)
if not s.get('bundle'):
 st.info('Generate explanations to export attribution files.');jump('Open Explainability Studio',3);st.stop()
maps,meta,comparison=s.bundle
if i==3:
 m=st.radio('Method',METHODS,horizontal=True)
 mode=st.radio('View',['Overlay','Heatmap only','Original'],horizontal=True)
 alpha=st.slider('Opacity',0.,1.,.65)
 view=st.radio('Evidence',['Positive','Negative magnitude','Signed'],horizontal=True) if m==METHODS[2] else 'Positive'
 a=maps[m];signed=view=='Signed'
 z=scale(-a if view.startswith('Negative') else a,signed)
 if np.ptp(z)==0:st.warning('Constant or empty attribution. Ranking is undefined.')
 # Project into the original field using the stored crop, then reduce for display.
 proj=f.restore(z);stride=max(1,int(np.ceil(max(gray.shape)/750)))
 fig=go.Figure()
 if mode!='Heatmap only':fig.add_trace(go.Heatmap(z=gray[::stride,::stride],colorscale='gray',zmin=0,zmax=1,showscale=False,dx=stride,dy=stride))
 if mode!='Original':fig.add_trace(go.Heatmap(z=proj[::stride,::stride],colorscale='RdBu_r' if signed else 'Magma',zmin=-1 if signed else 0,zmax=1,opacity=alpha if mode=='Overlay' else 1,dx=stride,dy=stride,colorbar=dict(title='Relative')))
 fig.update_yaxes(autorange='reversed',scaleanchor='x');fig.update_layout(height=570,plot_bgcolor='#101d2b',dragmode='zoom')
 chart(fig);st.caption('Zoom by dragging. Pixel coordinates use the original frame. Outside the crop no attribution is available. Each map has an independent scale. Brightness does not measure severity.')
 st.write(f"{m} · {meta['times'][m]:.3f} s")
if i in [2,4,7]:st.image(comparison,width='stretch')
st.caption(f"Applied target {meta['target']} · {meta['steps']} steps · IG completeness residual {meta['delta']:.5f} logit units")
if i==4:
 st.dataframe(pd.DataFrame([dict(method=m,seconds=meta['times'][m],positive_mass=float(maps[m].clip(0).sum()),negative_mass=float(maps[m].clip(max=0).sum())) for m in METHODS]),hide_index=True)
 st.caption('Raw units differ across methods. Faithfulness below describes the archived cohort only.')
 if (TABLE/'statistical_summary.csv').exists():
  h=history();st.dataframe(h[h.metric.isin(['deletion','insertion'])],hide_index=True)
if i in [3,4]:doc('explainability_methods')
download('Download comparison PNG',comparison,'comparison.png','image/png')
if i==7:
 download('Download settings JSON',json.dumps(meta,indent=2),'settings.json','application/json')
 if s.source.startswith('CC0') or st.checkbox('I am authorised to include the image pixels in this research PDF.'):
  download('Download analysis PDF',report(meta,s.scores,comparison),'analysis.pdf','application/pdf')
