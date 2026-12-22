#!/usr/bin/env python3
"""Prepare private, grouped, deterministic TSVs from Mkz-Prog/gost-ru-technical-ocr-dataset at 099292e. Requires Pillow. No source or label mutations. Optional vocabulary of allowed Unicode chars as UTF-8 lines (space allowed)."""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, csv, hashlib, json, os, re, statistics, unicodedata
from PIL import Image

REV='099292eae636fad86ae7b7c8a87771e78fd22867'
SEED='drenamer-gost-20261222-v1'

def sha(x): return hashlib.sha256(x).hexdigest()
def family(s):
    # Grouping only! Keep literal source transcription (incl. Cyrillic vs Latin) in labels.
    s=unicodedata.normalize('NFKC',s).casefold()
    s=re.sub(r'\d+', '#',s)
    s=re.sub(r'\b([а-яёa-z])-\1\b', '@-@', s)
    s=s.translate(str.maketrans({'з':'#'})) if re.fullmatch(r'формат [аa]з',s) else s
    return ' '.join(s.split())
def cat(s):
    if len(s)>40: return 'long'
    if re.search(r'[0-9]',s): return 'number-bearing'
    if re.search(r'[а-яё]',s,re.I):return 'words'
    return 'misc'

def run(root, out, vocab):
    src=root/'ocr_dataset'; csvp=src/'labels.csv'
    with csvp.open(encoding='utf-8-sig',newline='') as f:
        csvfile=csv.DictReader(f); assert csvfile.fieldnames==['filename','words']; pairs=list(csvfile)
    rows=[]; bypix=defaultdict(list); dims=Counter(); formats=Counter(); rawids=set(); chars=Counter(); lengths=[]
    assert len({r['filename'] for r in pairs})==len(pairs)==1000
    assert {r['filename'] for r in pairs}=={p.name for p in src.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'}}
    for r in pairs:
        name,t=r['filename'],r['words']; assert re.fullmatch(r'image_\d{4}\.(jpg|png)',name) and t and t==t.strip() and not any(x in t for x in '\t\r\n')
        path=(src/name).resolve(); raw=path.read_bytes(); digest=sha(raw); rawids.add(digest)
        with Image.open(path) as im:
            im.load(); w,h=im.size; formats[im.format]+=1; dims[(w,h)]+=1; rgb=im.convert('RGB')
            pix=sha(f'{w}x{h}\0'.encode()+rgb.tobytes())
        row=(name,t,pix,digest);rows.append(row);bypix[pix].append(row);chars.update(t);lengths.append(len(t))
    allowed=None if not vocab else set(vocab.read_text(encoding='utf-8').replace('\r','').split('\n'))|{' '}
    # One row per distinct decoded image. Exclude all conflicting pixels/labels rather than pick one.
    rejected={'same_pixels_same_label':[],'conflicting_labels':[],'oov':[], 'unreliable_visual':[]}; retained=[]
    for pix,ls in sorted(bypix.items()):
        ls=sorted(ls); labels={r[1] for r in ls};
        if len(labels)>1:
            rejected['conflicting_labels'] += [r[0] for r in ls]; continue
        rejected['same_pixels_same_label'] += [r[0] for r in ls[1:]]
        if allowed is not None and not set(ls[0][1])<=allowed:
            rejected['oov'].append(ls[0][0]); continue
        retained.append(ls[0]);
    # Group exact phrases and numerical template variants. Same family never straddles partitions.
    gs=defaultdict(list)
    for r in retained: gs[family(r[1])].append(r)
    assigned={}; splits={s:[] for s in ('train','val','test')}
    # Keep a family with uniquely supported character(s) in training when possible, chosen by seed hash,
    # using only label inventory (no OCR; no validation feedback). Not a claim of IID random test data.
    char_g=defaultdict(set)
    for g,rs in gs.items():
        for c in set(''.join(r[1] for r in rs)): char_g[c].add(g)
    protected={next(iter(v)) for v in char_g.values() if len(v)==1}
    stratum=defaultdict(list)
    for g,rs in gs.items():
        raw=min(r[1] for r in rs); stratum[cat(raw)].append(g)
    for k,glist in sorted(stratum.items()):
        glist=sorted(glist,key=lambda g:sha((SEED+'\0'+g).encode())); n=sum(len(gs[g]) for g in glist); totals={s:0 for s in splits}; target={'train':.8*n,'val':.1*n,'test':.1*n}
        for g in [g for g in glist if g in protected]:
            assigned[g]='train';totals['train']+=len(gs[g]);splits['train'].extend(gs[g])
        for g in sorted((g for g in glist if g not in protected),key=lambda g:-len(gs[g])):
            # Loss = unweighted global L2 error for each stratum; bases near 80/10/10 independent of group size
            w=len(gs[g]); s=min(target,key=lambda s:2*w*(totals[s]-target[s])+w*w)
            assigned[g]=s;totals[s]+=w;splits[s].extend(gs[g])
    out.mkdir(parents=True,exist_ok=True)
    report={'source':'https://huggingface.co/datasets/Mkz-Prog/gost-ru-technical-ocr-dataset','revision':REV,'license_declaration':'MIT in dataset card; dataset from TRDG and GOST.TTF (font not distributed here)','csv_sha256':sha(csvp.read_bytes()),'source_rows':len(pairs),'source_unique_transcripts':len({r[1] for r in rows}),'unique_raw_images':len(rawids),'unique_decoded_images':len(bypix),'source_codepoints':len(chars),'source_character_positions':sum(chars.values()),'char_counts':dict(sorted(chars.items())),'length_range':[min(lengths),max(lengths)],'actual_format':dict(formats),'actual_width_range':[min(x for x,y in dims),max(x for x,y in dims)],'actual_heights':dict(sorted(Counter({y:sum(v for (x,h),v in dims.items() if h==y) for x,y in dims}).items())),'groups':len(gs),'vocabulary_checked':allowed is not None,'oov':sorted(set(chars)-(allowed or set(chars))),'excluded_counts':{k:len(v) for k,v in rejected.items()},'excluded':rejected,'seed':SEED,'splits':{}}
    assert len({r[2] for v in splits.values() for r in v})==sum(map(len,splits.values()))
    for a in splits:
        for b in splits:
            if a!=b: assert not {family(r[1]) for r in splits[a]} & {family(r[1]) for r in splits[b]}
    allm=[]
    for name,rs in splits.items():
        rs=sorted(rs); ts=out/f'{name}.tsv'; txt=''.join(f'{(src/file).resolve()}\t{t}\n' for file,t,_,_ in rs); ts.write_text(txt,encoding='utf-8');
        ids=''.join(f'{file}\t{h}\t{t}\n' for file,t,p,h in rs); report['splits'][name]={'rows':len(rs),'labels':len({t for _,t,_,_ in rs}),'families':len({family(t) for _,t,_,_ in rs}),'char_types':len(set(''.join(t for _,t,_,_ in rs))),'file_sha_label_sha256':sha(ids.encode()),'char_positions':sum(len(t) for _,t,_,_ in rs)}
        allm.extend({'filename':file,'sha256':h,'label':t,'family':family(t),'split':name} for file,t,p,h in rs)
    # Reviewed manually on the source pixels (image_0042, image_0045, image_0049).
    # Keep baseline partitions stable. Never teach square/tofu as punctuation, never drop target characters.
    raw_train=sorted(splits['train']); bad_symbols=set('`^—‘’“”')
    rejected_visual=[r for r in raw_train if set(r[1]) & bad_symbols]; clean=[r for r in raw_train if not (set(r[1]) & bad_symbols)]
    (out/'train_clean.tsv').write_text(''.join(f'{(src/file).resolve()}\t{t}\n' for file,t,_,_ in clean),encoding='utf-8')
    report['post_split_visual_qc']={'method':'Remove entire training phrase if GOST typeface lacks the source characters evidenced in manual montage. Leave holdouts fixed; report missing-glyph flag separately if ever present in holdout.', 'rows_before':len(raw_train),'rows_after':len(clean),'excluded_file_ids':[r[0] for r in rejected_visual], 'validation_excluded':0,'test_excluded':0}
    (out/'manifest.json').write_text(json.dumps(sorted(allm,key=lambda r:r['filename']),ensure_ascii=False,indent=2),encoding='utf-8'); (out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps({k:v for k,v in report.items() if k not in ('char_counts','excluded')},ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--vocab',type=Path);a=p.parse_args();run(a.root,a.out,a.vocab)
