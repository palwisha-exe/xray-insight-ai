"""Build both report formats from reviewed study notes and measured outputs."""
import csv
import re
from pathlib import Path
from html import escape
import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, PageBreak, Spacer

root = Path(__file__).resolve().parents[1]
docs = root/'docs'
out = root/'results/reports'
fig = root/'results/figures'
title = 'Comparative Evaluation of Explainable Artificial Intelligence Techniques for Multi-Label Chest Radiograph Classification Using Pretrained DenseNet-121'
author = 'Palwisha Mirani'
def read(name):
    return (docs/(name+'.md')).read_text().strip()

def build():
    out.mkdir(exist_ok=True)
    for name in ['Vera','VeraBd']:
        pdfmetrics.registerFont(TTFont(name,str(Path(reportlab.__file__).parent/'fonts'/(name+'.ttf'))))
    navy='#132A41'
    teal='#086B67'
    def style(size, bold=False, color=navy):
        return ParagraphStyle('text',fontName='VeraBd' if bold else 'Vera',fontSize=size,leading=size*1.42,textColor=HexColor(color),spaceAfter=9,keepWithNext=bold)
    story=[]
    md=[]
    def section(name, text):
        md.append('## '+name+'\n\n'+text)
        story.append(Paragraph(escape(name),style(15,True,teal)))
        for p in text.splitlines():
            if not p.strip(): continue
            html=re.sub(r'\[([^]]+)\]\((https?://[^ ]+)\)',r'<a color="#086B67" href="\2">\1</a>',escape(p.lstrip('# ').replace('**','').replace(chr(96),'')))
            story.append(Paragraph(html,style(9.5)))
    def picture(n):
        f=f'figure-{n:02}.png'
        cap=(fig/'captions.txt').read_text().splitlines()[n-1]
        md.append(f'![{cap}](../results/figures/{f})\n\n{cap}')
        im=Image(str(fig/f),width=475,height=245,kind='proportional')
        im.keepWithNext=True
        story.extend([im,Paragraph(escape(cap),style(8,False,teal))])
    credit=author+' · Biomedical Engineering Graduate · Mehran University of Engineering and Technology, Pakistan'
    md.append('# '+title+'\n\n'+credit+'\n\nIndependent computational study. Educational use only. No peer review or clinical validation.')
    story.extend([Spacer(1,55),Paragraph('XRAYINSIGHT AI   /   RESEARCH REPORT',style(11,True,teal)),Paragraph(title,style(23,True)),Paragraph(credit,style(11)),Paragraph('Independent computational study. Educational use only. No peer review or clinical validation.',style(9)),Spacer(1,20)])
    section('Abstract','In 162 frontal radiographs, a pretrained classifier reached macro AUROC 0.670 across seven weak labels. On 30 selected image–target pairs, Grad-CAM showed the most favourable mean curve areas under blur, which itself raised scores in 21 of 30 pairs. Grad-CAM++ placed the largest mean share of positive energy inside 15 target box unions. Numerical integration errors affected some Integrated Gradients maps. These criteria answer distinct questions about the model.')
    story.append(PageBreak())
    section('Introduction',read('project_overview'))
    section('Problem statement',read('methodology').split('\n')[0])
    section('Research motivation','Interpreting an attractive overlay requires checks against changes in the model, the input and the scoring procedure.')
    section('Research objectives','Compare three attribution rules at fixed weights, measure their costs and quantify disagreement among evaluation criteria.')
    section('Research questions','Which ranking changes the target score most rapidly? How stable are maps to mild changes? Do high attribution regions fall within available boxes?')
    section('Related work','Huang et al. introduced dense feature reuse. Selvaraju et al. and Chattopadhay et al. proposed activation-based localisation methods. Sundararajan et al. integrated gradients along an input path. Randomisation checks and region perturbation studies motivate testing both model dependence and changes in output scores.')
    picture(1)
    section('Dataset description',read('dataset_card')+'\n\n'+read('data_provenance'))
    section('Model architecture',read('model_card'))
    picture(2)
    section('Mathematical foundations',read('mathematical_foundations'))
    section('Explainability techniques',read('explainability_methods'))
    picture(8)
    section('Experimental design',read('experimental_protocol'))
    section('Evaluation metrics','\n'.join(read('methodology').splitlines()[1:])+'\nLower deletion and higher insertion integrals indicate faster removal and recovery under the specified replacement rule. Average precision weights precision by recall increments.')
    rows=list(csv.DictReader((root/'results/tables/classification_metrics.csv').open()))
    result=read('results_and_discussion').split('\n\n')
    section('Results',result[0]+'\n\n'+'\n'.join(f"{r['label']}   /   {r['positive']} tagged   /   AUROC {float(r['AUROC']):.3f}   /   AP {float(r['AP']):.3f}" for r in rows))
    picture(13)
    picture(14)
    section('Statistical analysis',read('statistical_analysis'))
    section('Comparative discussion',result[1])
    picture(9)
    picture(10)
    section('Stability and localisation',result[2])
    picture(11)
    picture(15)
    section('Computational cost',result[3])
    picture(12)
    section('Failure cases',read('failures'))
    section('Post hoc sensitivity analysis',read('sensitivity'))
    picture(17)
    section('Limitations',read('limitations'))
    section('Ethical considerations',read('ethical_considerations'))
    section('Conclusion','The blur control strongly changes target scores. The measured ordering warrants replication with other replacement operators. Box energy and stability alone cannot establish a faithful explanation or identify disease.')
    section('Future work','Prespecify a convergence tolerance, increase independent patient coverage, expand randomisation controls and compare replacement rules on an independently annotated cohort.')
    section('References',read('references'))
    (docs/'final_research_report.md').write_text('\n\n'.join(md)+'\n')
    def footer(c,d):
        c.setFillColor(HexColor(teal))
        c.setFont('Vera',8)
        c.drawString(52,28,'XRAYINSIGHT AI     /     INDEPENDENT STUDY                                      PALWISHA MIRANI')
        c.drawRightString(540,28,str(d.page))
    SimpleDocTemplate(str(out/'research.pdf'),pagesize=(595,842),topMargin=45,bottomMargin=52,leftMargin=52,rightMargin=52,title=title,author=author).build(story,onFirstPage=footer,onLaterPages=footer)
if __name__=='__main__':
    build()
