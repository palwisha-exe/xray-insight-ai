from src.model_loader import ROOT
from src.imaging import load_image
import json
D=ROOT/'data/external'
def dataset():return json.loads((D/'private.json').read_text())
def frame(k):return load_image((D/(k+'.jpg')).read_bytes())
