"""Deterministic licensed single-font rasteriser (OFL LibreCAD LFF A/B and Noto). No external renderer, system font lookup, or fallback. Returns canonical and final pixel IDs."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
from PIL import Image,ImageDraw,ImageFilter,ImageFont,ImageOps
from fontTools.ttLib import TTFont
import hashlib,math,io,re,random,struct,numpy as np
ROOT=Path(__file__).resolve().parents[1]; I=ROOT/'inputs';H=lambda b:hashlib.sha256(b).hexdigest(); LFF={}; SPACE=' '; FONT_IDS=('ar','br','sans','mono','serif')
def pix(im): return H(struct.pack('<II',*im.size)+im.tobytes())
def arc(p,q,b):
 if not b or p==q:return [q]
 dx=q[0]-p[0];dy=q[1]-p[1]; l=math.hypot(dx,dy); f=(1-b*b)/(4*b); cx=(p[0]+q[0])/2-dy*f; cy=(p[1]+q[1])/2+dx*f; a=math.atan2(p[1]-cy,p[0]-cx); change=4*math.atan(b);radius=l*(1+b*b)/(4*abs(b));steps=max(3,round(abs(change)*max(1,radius)*3)); return [(cx+radius*math.cos(a+change*j/steps),cy+radius*math.sin(a+change*j/steps))for j in range(1,steps)]+[q]
def lff(name):
 if name in LFF:return LFF[name]
 s=(I/(name+'.lff')).read_text(); assert 'SIL OPEN FONT LICENSE Version 1.1' in s; gap=float(re.search(r'LetterSpacing:\s+([0-9.]+)',s)[1]); wgap=float(re.search(r'WordSpacing:\s+([0-9.]+)',s)[1]); glyphs={}; glyph=None
 for ln in s.splitlines():
  if ln.startswith('['):glyph=chr(int(ln.split(']')[0][1:],16));glyphs[glyph]=[]
  elif ln and not ln.startswith('#'):
   assert glyph is not None,ln; pts=[]
   for token in ln.split(';'):
    if not token:continue
    z=token.split(',');xy=(float(z[0]),float(z[1])); bulge=float(z[2][1:]) if len(z)>2 and z[2].startswith('A') else 0.
    if pts:pts.extend(arc(pts[-1],xy,bulge))
    else:pts.append(xy)
   if pts:glyphs[glyph].append(pts)
 LFF[name]=glyphs,gap,wgap;return LFF[name]
@lru_cache(None)
def cmap(f):return lff(f)[0] if f in ('ar','br') else TTFont(I/(f+'.ttf')).getBestCmap()
@lru_cache(maxsize=60)
def ft(f,sz):return ImageFont.truetype(str(I/(f+'.ttf')),sz)
@lru_cache(maxsize=12000)
def lff_glyph(f,ch,cap):
 gs,gap,wgap=lff(f); k=cap/8.5;stroke=max(1,round(k*(.62 if f=='ar' else .86)));p=stroke+3; base=math.ceil(13.5*k)+p; total=base+math.ceil(7*k)+p
 if ch==' ':return Image.new('L',(max(1,round((wgap+gap)*k)),total)),max(1,round((wgap+gap)*k))
 lines=gs[ch]; xs=[x for line in lines for x,y in line];xmin=min(0,min(xs));right=max(xs)-xmin; g=Image.new('L',(max(1,math.ceil(right*k)+2*p+2),total));d=ImageDraw.Draw(g)
 for pts in lines:
  pp=[(p+(x-xmin)*k,base-y*k) for x,y in pts];d.line(pp,fill=255,width=stroke,joint='curve');
  for x,y in [pp[0],pp[-1]]: d.ellipse((x-stroke*.46,y-stroke*.46,x+stroke*.46,y+stroke*.46),fill=255)
 return g,max(1,round((right+gap)*k))
@lru_cache(maxsize=3500)
def glyph_sig(f,ch):
 if ch==' ':return 'space'
 if f in ('ar','br'):
  if ch not in cmap(f):return None
  g,adv=lff_glyph(f,ch,34)
  if not g.getbbox():return None
  return pix(g.crop(g.getbbox()))+':'+str(adv)
 if ord(ch) not in cmap(f) or cmap(f).get(ord(ch))=='.notdef':return None
 font=ft(f,64);mask=font.getmask(ch,'L');
 if not mask.getbbox():return None
 def mkey(m): return H(struct.pack('<II',*m.size)+bytes(m))
 key=mkey(mask);missing=mkey(font.getmask('\u0378','L'))
 if key==missing:return None
 return key+':'+str(round(font.getlength(ch)*64))
def safe(f,s):return all(glyph_sig(f,c) for c in set(s))
def visual_key(f,s):return H(('\0'.join(glyph_sig(f,c)for c in s)).encode())
def raw(f,s,sz):
 if f in ('ar','br'):
  acc=[lff_glyph(f,ch,sz)for ch in s];m=Image.new('L',(sum(a for g,a in acc)+sz,acc[0][0].height));x=0
  for g,a in acc:
   # Pillow optical max via masked paste of constant white: never erase neighbouring ink.
   m.paste(255,(x,0,x+g.width,g.height),g);x+=a
 else:
  fn=ft(f,round(sz*1.35));l,t,r,b=fn.getbbox(s);m=Image.new('L',(max(r-l+8,1),b-t+8));ImageDraw.Draw(m).text((4-l,4-t),s,font=fn,fill=255)
 box=m.getbbox()
 if not box:raise ValueError('empty')
 return m.crop(box)
def finish(f,s,seed,domain,split):
 rng=random.Random(seed); gg=np.random.default_rng(seed%2**63); scale=3;dsize=rng.choice((17,20,23,26,29,32)); m=raw(f,s,dsize*scale);pad=scale*3; sh=rng.choice([0.,0.,.04,.09,.15,-.035]) if domain!='old_general' else rng.choice([0.,0.,.035,.09]);m=ImageOps.expand(m,border=(math.ceil(abs(sh)*m.height)+pad,pad),fill=0);m=m.transform(m.size,Image.Transform.AFFINE,(1.,sh,-sh*m.height/2,0.,1.,0.),resample=Image.Resampling.BICUBIC)
 aspect=rng.choice([.85,.94,1.,1.04,1.10]);m=m.resize((max(2,round(m.width*aspect/scale)),max(2,round(m.height/scale))),Image.Resampling.LANCZOS); pad_x,pad_y=rng.randint(3,8),rng.randint(3,6);m=ImageOps.expand(m,border=(pad_x,pad_y),fill=0)
 # Pixel visibility QC on positive foreground before/after scan. No cropped-away characters or synthetic spelling edits.
 orig=np.array(m); real=(orig>75); assert int(real.sum())>=max(4,len(s)); bg=rng.randint(242,255);ink=rng.randint(4,44); a=bg-(orig.astype(np.float32)/255.)*(bg-ink); style=rng.choices(['clean','soft','jpeg','grain','edge'],[33,18,19,19,11])[0]
 if style in ('grain','edge'):
  a+=gg.normal(0.,2.8 if style=='grain' else 1.4,a.shape)
  if style=='edge': # line fragment *outside* label; never paint over a character
   j=rng.randrange(1,max(2,pad_y)); w=a.shape[1]; lo=rng.randrange(w//5+1);hi=min(w,rng.randrange(max(lo+1,w//3),max(lo+2,int(.75*w))));a[j,lo:hi]=rng.randrange(95,150)
 im=Image.fromarray(np.uint8(np.clip(a,0,255)))
 if style=='soft':im=im.filter(ImageFilter.GaussianBlur(radius=.38))
 if style=='jpeg':
  b=io.BytesIO();im.save(b,'JPEG',quality=rng.randint(57,85));b.seek(0);im=Image.open(b).convert('L')
 a=np.asarray(im); post=(a<195); retention=(post&real).sum()/max(1,real.sum());
 if retention<.86:raise ValueError('lost ink')
 # CTC shape lower bound: app min width=320; for wider lines floor(width/8) is conservative.
 d=a<220; cnt=d.sum(axis=1); good=(cnt>=max(2,im.width//140)) & (cnt<im.width*.85); ys=np.flatnonzero(good)
 if len(ys)<1 or ys[-1]-ys[0]<2:raise ValueError('ROI')
 y0,y1=int(ys[0]),int(ys[-1])+1;xs=np.flatnonzero(d[y0:y1][cnt[y0:y1]<im.width*.85].any(axis=0));
 if not len(xs):raise ValueError('ROI')
 margin=max(1,(y1-y0)//6); w=max(320,min(1280,math.ceil(48.*(xs[-1]+1-xs[0]+2*margin)/(y1-y0+2*margin))));T=w//8;need=len(s)+sum(c==v for c,v in zip(s,s[1:]))
 if need>T:raise ValueError('CTC')
 return im,{'style':style,'font':f,'cap_px':dsize,'shear':sh,'aspect':aspect,'roi_width':w,'ctc_lower':T,'ctc_need':need,'ink_retained':round(float(retention),3),'pixel_sha':pix(im),'glyph_sequence':visual_key(f,s)}
