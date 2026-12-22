#!/usr/bin/env python3
"""Optional drawn, empty or distracting field crops, NOT part of frozen fit/dev/test or model selection."""
from pathlib import Path
from PIL import Image,ImageDraw
import json, random
B=Path(__file__).resolve().parents[1];N=B/'negative_controls';N.mkdir(exist_ok=True)
if __name__=='__main__':
 out=[]
 for kind in ('empty','border','speckle','line_cross'):
  for k in range(5):
   rng=random.Random(74101+k);im=Image.new('L',(rng.randint(180,270),rng.randint(36,51)),rng.randint(239,254));d=ImageDraw.Draw(im);w,h=im.size
   if kind in ('border','line_cross'):d.line((0,3,w-1,3),fill=45,width=1)
   if kind=='line_cross':d.line((w//3,0,w//3,h-1),fill=67,width=1)
   if kind=='speckle':
    for _ in range(4):
     x,y=rng.randint(0,w-2),rng.randint(0,h-2);d.point((x,y),fill=104)
   p=N/f'{kind}-{k}.png';im.save(p);out.append({'id':p.stem,'kind':kind,'expected':'no valid name or designation (abstain at field level, not an empty CTC training label)'})
 (N/'description.json').write_text(json.dumps(out,indent=2));print('optional controls:',len(out))
