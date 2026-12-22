#!/usr/bin/env python3
"""Bounded independent proxy-training corpus; original titles/identifiers are invented, not reverse-engineered from held-out drawings. Select families first; never read PDF, filename, OCR output or private record. Do not use blind for model selection."""
from pathlib import Path
from collections import Counter,defaultdict
import bisect,bz2,csv,hashlib,io,json,random,re,unicodedata as U,sys,struct,statistics,os
from render import H,pix,finish,safe,glyph_sig,visual_key,FONT_IDS
B=Path(__file__).resolve().parents[1];I=B/'inputs'; alphabet=set(json.loads((B/'alphabet.json').read_text())[1:]);SS=('train','dev','test');DS=('old_cad','old_general','new_tech'); target={'old_cad':(720,192,224),'old_general':(720,200,240),'new_tech':(1320,260,320)}; seed='DRenamer-public-proxy-v20261223.1';
def compact(s):return ' '.join(U.normalize('NFKC',s).casefold().split())
TR=str.maketrans('авекморстухін','abekmopctyxih');
def skeleton(s):return re.sub(r'[0-9]+','#',compact(s).translate(TR));
def stable(*x):return int(H(('\0'.join([seed]+[str(y) for y in x])).encode())[:16],16)
modules={'train':('ЖФ ЦГ ЛШ УМГ ZFX NQK BJG'.split(),'Бандаж Валик Вкладыш Втулка Гильза Держатель Жиклёр Замок Зарядник Кабель Каркас Клапан Кожух Компенсатор Коромысло Лоток Накладка Обечайка Опора Патрон Поддон Ригель Стакан Фиксатор Шкив'.split(),'каретки шарнира муфты натяжителя упора шпинделя привода фаски призмы траверсы валика сервопривода золотника суппорта матрицы ступицы воротка'.split()),'dev':('ГЭЮ ЧЩ ДЖ MJD FHQ'.split(),'Башмак Гребень Дистанцер Заглушка Зажим Захват Кассета Катушка Кольцо Кулиса Магнит Обойма Пластина Пробка Пружина Розетка Сектор Тарелка Трубка Шпонка Штифт'.split(),'редуктора фиксатора копира эксцентрика домкрата рычага пружины цапфы барабана катушки оправки прижима заслонки раздатчика'.split()),'test':('ШВЛ ЮЧ ЩЗ FZV JPD'.split(),'Балка Буфер Бюгель Венец Вилка Гребёнка Зубец Клемма Консоль Корзина Кронштейн Крыльчатка Линейка Муфта Поворотник Проставка Рукоятка Салазки Тяга Уловитель Шайба'.split(),'опору распорку заготовку защёлку крышку рукоятку решётку планку пластину мембрану манжету плиту стойку каретку'.split())}
# Disjoint literal grammar templates across splits; different historic series and fresh technical series.
code={
 ('old_cad','train'):['{h}.{a:04}.{b:02}-{c:03}','{h}-{a:03}.{c:03}.{b:02}','{h} {c:03}-{a:04} {s}','{h}.{b:02}-{a:04} {s}'],
 ('old_cad','dev'):['{h} {b:02}.{c:03}-{a:04}','{h}-{b:02} {a:04}.{c:03}','{h}.{a:04} {s}-{c:03}'],
 ('old_cad','test'):['{h}-{c:03}-{b:02}.{a:04}','{h}.{c:03} {a:04}-{b:02}','{h} {s}.{a:04}.{b:02}'],
 ('new_tech','train'):['{h}.{a:04}-{s}{b:02}','{h}{b:02}.{a:04}-{c:03}','{s}.{h}-{a:04}.{c:03}','{h}-{c:03}.{s} {a:04}'],
 ('new_tech','dev'):['{s}-{c:03}.{h}{a:04}','{h}.{s}.{a:04}-{b:02}','{h} {a:04}.{s}-{c:03}'],
 ('new_tech','test'):['{s} {h}.{c:03}.{a:04}','{h}{a:04}-{b:02}.{s}','{h}.{b:02} {s}{a:04}']}
oldnames={'train':['{n} {m}','{n} {m} № {b}','{n} {m}, поз. {b}'],'dev':['{n} для {m}','{n} для {m} №{b}'],'test':['{n} под {m}','{n} под {m}, тип {b}']}
newnames={'train':['Узел: {n} {m}','{n} {m}, серия {s}','{n} {m} ({h}-{b})'],'dev':['{n} для {m}, вид {s}','{n} для {m} — {h}'],'test':['{n} под {m}, ряд {b}','{n} под {m} ({s}.{c})']}
meas={'train':['Ø{b},{d} ±0,{e} мм','Размер {c}.{d} × {b},{e}','М{b}×1,{d} — {h}','Номинал {b},{d} мм; R{e}','Масса {b},{d} кг','No. {c}.{b}-C{d}','Поле ±0,{d} мм'], 'dev':['Вал ⌀{b},{d} / {e} мм','Шаг {b},{d}; М{c}','Радиус R{b}.{d} мм','Ref. {h} {c}:{b}','Сечение {b}×{c}, Ø{d}'],'test':['Нар. Ø{b}.{d}, t {e}','Контроль {b},{d} ±{e}','T=({b},{d} ± 0,{e})','Scale {b}:{c} / {h}','Отв. ⌀{b}х{d} мм']}
pairpatterns={'train':['{h}-{a:04}.{v}{b:02}','{s}.{a:04} {v}-{b:02}'],'dev':['{v}.{c:03}-{h}{a:04}','{h} {v}{b:02}.{a:04}'],'test':['{s}{v}.{a:04}-{h}','{a:04}-{h}.{b:02}{v}']}
pairs=[('8','В'),('3','З'),('0','О'),('6','б'),('1','I'),('И','Й'),('Е','Ё'),('Ш','Щ'),('Ь','Ъ'),('5','S'),('Х','×'),('.',','),('-','.'),('2','Z')]
# Entire Tatoeba semantic text variables and their near duplicates stay in one optical partition where detectable.
stops=re.compile(r'(https?|@|\bwww\b|\d{7}|уби[йть]|самоуб|наркот|секс|убий|насил|порно|k[ie]ll|suicid|murder|fuck|shit|sexual|нарка|забой|убити|вбити)',re.I)
Ghist=set();Gspecial=set()
with (I/'gost-labels.csv').open(encoding='utf-8-sig',newline='')as f:
 for row in csv.DictReader(f):
  t=row['words'];Ghist.add(compact(t));
  if len(t)>=9 and any(c.isdigit() for c in t)and any(c.isalpha()for c in t)and ' ' not in t:Gspecial.add(compact(t))

def docrecord(domain,split,k):
 si=SS.index(split);r=random.Random(stable('line',domain,split,k));heads,ns,ms=modules[split];h=r.choice(heads);s=r.choice(['КЛ','МП','ПШ','ТК','КЦ','ПР']if ord(h[0])>127 else ['FT','KQ','DX','RQ','YZ']); v=dict(h=h,n=r.choice(ns),m=r.choice(ms),s=s,a=r.randint(0,9999),b=r.randint(2,98),c=r.randint(0,989),d=r.randint(1,9),e=r.randint(1,9));ct=r.randint(0,99)
 if domain=='old_cad':
  if ct<65:kind='designation'; pat=r.choice(code[domain,split])
  else:kind='name';pat=r.choice(oldnames[split]);
 else:
  if ct<35:kind='designation';pat=r.choice(code[domain,split])
  elif ct<60:kind='name';pat=r.choice(newnames[split]);
  else:kind='measurement';pat=r.choice(meas[split]);
 t=pat.format(**v);literal=pat if kind!='designation' else 'identifier:'+pat;family=H((domain+'\0'+literal+'\0'+(h if kind=='designation' else (v['n'] if kind=='name' else 'grammar'))).encode())[:20]; lang='mixed'if not t.isascii()and bool(re.search(r'[A-Za-z]',t))else('eng'if t.isascii()else'rus');return {'text':t,'source':'own-generated','lang':lang,'kind':kind,'template':H(literal.encode())[:18],'family':family,'source_id':f'{domain}.{split}.{k}','pair_id':''}

def pair_records(split,k):
 r=random.Random(stable('pairs',split,k)); heads=modules[split][0];h=r.choice(heads); v=dict(h=h,s=r.choice(['ГЦ','АЖ','РТ'] if not h.isascii() else ['DJ','RF','ZX']),a=r.randrange(10000),c=r.randrange(1000),b=r.randrange(100)); ab=pairs[k%len(pairs)];pat=r.choice(pairpatterns[split]);family=H(('pair\0'+pat+'\0'+h+'\0'+str(k%len(pairs))).encode())[:20]; pid=H(('pair/'+split+'/'+str(k)).encode())[:18];
 return [{'text':pat.format(v=x,**v),'source':'own-generated','lang':'mixed' if (not h.isascii() and x.isascii() and x.isalpha())or(h.isascii()and not x.isascii())else('eng'if h.isascii()else 'rus'),'kind':'confusable_pair','template':H(('pair:'+pat).encode())[:18],'family':family,'source_id':f'pair.{split}.{k}.{j}','pair_id':pid}for j,x in enumerate(ab)]

def general_source():
 p={s:defaultdict(list)for s in SS}
 for lang in ('rus','eng','ukr','bel'):
  for ln in bz2.open(I/(lang+'.bz2'),'rt',encoding='utf-8'):
   parts=ln.rstrip('\n').split('\t'); sid,l,t=parts[:3]
   if l!=lang or t!=t.strip()or not 6<=len(t)<=39 or not set(t)<=alphabet or stops.search(t) or re.search(r'[\r\n\t\x00-\x1f]',t) or not any(c.isalpha()for c in t):continue
   fam=skeleton(t);key=stable('tatoeba_split',fam)%100;s='train'if key<64 else'dev'if key<81 else'test';
   p[s][lang].append((stable('order',sid),{'text':t,'source':'Tatoeba-CC0-original','lang':l,'kind':'general','source_id':f'tatoeba.{sid}','family':H(('tat\0'+fam).encode())[:20],'template':'','pair_id':''}))
  for s in SS:p[s][lang].sort(key=lambda z:z[0])
 return p

def shing(t):
 s=' '+compact(t)+' ';return {s[i:i+4]for i in range(len(s)-3)}
class Registry:
 def __init__(self):self.norm={};self.glyphs={};self.pixel={};self.family={};self.template={};self.skeleton={};self.grams={};self.index=defaultdict(list);self.bad=Counter()
 def accept(self,rec,sp):
  t=rec['text'];k=compact(t)
  if not t or not set(t)<=alphabet or k in self.norm or k in Ghist or any(s in k for s in Gspecial):return False
  if self.family.get(rec['family'],sp)!=sp or (rec['template'] and self.template.get(rec['template'],sp)!=sp):return False
  if self.skeleton.get(skeleton(t),sp)!=sp:return False
  if rec['kind']=='general':
   a=shing(t); hits=Counter(n for g in a for n in self.index[g]);
   for n,m in hits.most_common(14):
    z,q=self.grams[n];
    if q!=sp and m/len(a|z)>=.72:return False
  return True
 def register(self,r,sp):
  k=compact(r['text']);self.norm[k]=sp;self.family[r['family']]=sp;self.skeleton[skeleton(k)]=sp;
  if r['template']:self.template[r['template']]=sp
  if r['kind']=='general':
   a=shing(r['text']);self.grams[k]=(a,sp)
   for g in a:self.index[g].append(k)

def pick_font(rec,domain,sp,recseed):
 fs=(['ar']*4+['br']*4+['mono','sans','sans'])if domain=='old_cad'else(['sans']*5+['mono']*3+['ar','br'] if domain=='old_general'else ['ar']*3+['br']*3+['sans']*3+['mono']*2)
 if sp=='test':fs+=['serif']*3
 r=random.Random(recseed);r.shuffle(fs);return list(dict.fromkeys(f for f in fs if safe(f,rec['text'])))

def run():
 progress=I/'sources.json';assert progress.is_file(); reg=Registry(); gen=general_source(); outrows=defaultdict(list); allmeta=[]; counter=Counter(); imap={}; accepted_pairs=Counter()
 for sp in SS:
  si=SS.index(sp); image_folder=(B/'locked'/'images'if sp=='test'else B/'images'/sp);image_folder.mkdir(parents=True,exist_ok=True)
  for dom in DS:
   goal=target[dom][si]; records=[]
   def materialize(rec,preffered=None,force=None):
    if not reg.accept(rec,sp):return None
    t=rec['text'];sd=stable('render',rec['pair_id'] or rec['source_id'],sp);fs=pick_font(rec,dom,sp,sd);fs=[force]if force and force in fs else([]if force else fs)
    for font in fs:
     fp=visual_key(font,t);kk=(font,fp);ex=reg.glyphs.get(kk)
     if ex is not None and ex!=t:counter['unaugmented_glyph_conflict']+=1;continue
     try:im,meta=finish(font,t,sd,dom,sp)
     except ValueError as er:counter[str(er)]+=1;continue
     if meta['pixel_sha'] in reg.pixel:counter['decoded_pixel_collision']+=1;continue
     # This function prepares only. Paired siblings commit together after BOTH pass.
     ident=H(f'{seed}\0{sp}\0{dom}\0{rec["source_id"]}'.encode())[:22];path=image_folder/(dom+'_'+ident+'.png');return (rec,meta,im,path,kk)
   def commit(z):
    rec,meta,im,path,kk=z;im.save(path,compress_level=4);reg.pixel[meta['pixel_sha']]=sp;reg.glyphs[kk]=rec['text'];reg.register(rec,sp)
    row=dict(rec,**meta,id=path.stem,domain=dom,split=sp,path=str(path),sha256=H(path.read_bytes()));records.append(row);allmeta.append(row)
   if dom=='old_general':
    qu={'rus':round(goal*.44),'eng':round(goal*.34),'bel':round(goal*.13)};qu['ukr']=goal-sum(qu.values());
    for lang in ('rus','eng','bel','ukr'):
     n=0
     for _,rec in gen[sp][lang]:
      z=materialize(rec)
      if z:commit(z);n+=1
      if n==qu[lang]:break
     if n!=qu[lang]:raise RuntimeError(('language insufficient',sp,lang,n,qu[lang]))
   else:
    if dom=='new_tech':
     want=round(.18*goal/2); k=0
     while accepted_pairs[sp]<want:
      k+=1; rs=pair_records(sp,k);sd=stable('pairfont',sp,k);cands=pick_font(rs[0],dom,sp,sd);ok=False
      for f in cands:
       if not safe(f,rs[1]['text']) or visual_key(f,rs[0]['text'])==visual_key(f,rs[1]['text']):continue
       zs=[materialize(r,force=f)for r in rs]
       if all(zs) and zs[0][1]['pixel_sha']!=zs[1][1]['pixel_sha'] and compact(rs[0]['text'])!=compact(rs[1]['text']):
        for z in zs:commit(z)
        accepted_pairs[sp]+=1;ok=True;break
      if not ok:counter['pair_attempt_rejected']+=1
      if k>want*12:raise RuntimeError('pair quota')
    k=0
    while len(records)<goal:
     k+=1;z=materialize(docrecord(dom,sp,k));
     if z:commit(z)
     if k>goal*60:raise RuntimeError(('cannot fill',sp,dom,len(records),goal))
   outrows[dom,sp]=sorted(records,key=lambda r:stable('manifest order',r['id'])); print(sp,dom,len(records),flush=True)
  # train+dev may be consumed only after all split-constraints and final receipt are passed. Smoke is distinct.
 A=''.join; orig=[]; blind=[]; blindproof=[]
 for (dom,sp),records in outrows.items():
  path=B/('locked'if sp=='test'else 'splits');path.mkdir(exist_ok=True); tsv=A(f'{r["path"]}\t{r["text"]}\n'for r in records);(path/f'{dom}_{sp}.tsv').write_text(tsv)
  if dom=='old_cad':(path/f'old_cad_designations_{sp}.tsv').write_text(A(f'{r["path"]}\t{r["text"]}\n'for r in records if r['kind']=='designation'))
  for r in records:
   hidden={k:v for k,v in r.items()if k not in ('text','path','source_id')};hidden.update(text_sha=H(r['text'].encode()),normalized_sha=H(compact(r['text']).encode()),skeleton_sha=H(skeleton(r['text']).encode()),source_id_sha=H(r['source_id'].encode()));blindproof.append(hidden)
   (blind if sp=='test'else orig).append(r)
 def jsls(p,rs):p.write_text(''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n'for r in rs))
 jsls(B/'splits'/'metadata.jsonl',orig);jsls(B/'locked'/'metadata.jsonl',blind);jsls(B/'audit_ids_no_text.jsonl',blindproof)
 report={'seed':seed,'truth':'old_cad and old_general are public proxies, not original PP-OCR/SHX production data; fresh tech is synthetic; HF only diagnostics outside original train','pools':{},'blocked_attempts':dict(counter),'paired_families':dict(accepted_pairs),'sources_sha256':H((I/'sources.json').read_bytes()),'metadata_no_text_sha256':H((B/'audit_ids_no_text.jsonl').read_bytes()),'limitations':['Tatoeba groups near-identical surface strings across splits; semantic translations across languages not proven absent.','Finite stroke proxies, not original SHX; formats are invented, not company layouts.','One optical renderer per shape family; only Noto Serif is a test-only font.','No private documents/filenames/inference/errors used as training/selection source.']}
 for (dom,sp),rs in outrows.items():
  f=B/('locked'if sp=='test'else'splits')/f'{dom}_{sp}.tsv';report['pools'][dom+'_'+sp]={'count':len(rs),'labels':len({r['text']for r in rs}),'families':len({r['family']for r in rs}),'templates':len({r['template']for r in rs if r['template']}),'kinds':dict(Counter(r['kind']for r in rs)),'languages':dict(Counter(r['lang']for r in rs)),'fonts':dict(Counter(r['font']for r in rs)),'characters':len(set(''.join(r['text']for r in rs))),'min_ink_retained':min(r['ink_retained']for r in rs),'portable_id_bytes_label_sha256':H(''.join(f'{r["id"]}\t{r["sha256"]}\t{r["text"]}\n'for r in rs).encode()),'tsv_sha256':H(f.read_bytes())}
 for attr in ('id','family','template','normalized_sha','skeleton_sha','pixel_sha','glyph_sequence','source_id_sha'):
  groups={s:{r[attr]for r in blindproof if r['split']==s and r[attr]}for s in SS};cross=sum(len(groups[a]&groups[b])for a,b in [('train','dev'),('train','test'),('dev','test')]);assert cross==0,(attr,cross); report.setdefault('cross_split_intersection',{})[attr]=cross
 (B/'corpus_manifest.json').write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)); print('complete',len(blindproof),flush=True)
if __name__=='__main__':run()
