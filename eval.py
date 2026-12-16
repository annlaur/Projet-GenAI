"""Recalcule les métriques et comparaisons à partir des images sauvegardées."""
import csv, json, itertools, datetime
import numpy as np
import torch
from project import ROOT, OUT, P, CLASSES, DEVICE, load_data, load_model, freeze_cases
from pathlib import Path
MAIN=['vae','gan',f'ddpm_ddim_{P["main_steps"]}',f'latent_ddim_{P["main_steps"]}']
@torch.no_grad()
def features(model,x):
    f=[]; p=[]
    for batch in torch.as_tensor(x).float().split(256):
        batch=batch.to(DEVICE); f.append(model.features(batch).cpu()); p.append(model(batch).argmax(1).cpu())
    return torch.cat(f),torch.cat(p).numpy()
def kid(a,b):
    # KID: estimateur MMD² non biaisé, noyau polynomial degré 3.
    # Features CNN QuickDraw fixes, pas Inception: KID adapté au domaine.
    rng=np.random.default_rng(42); vals=[]; n=min(100,len(a),len(b))
    for _ in range(10):
        x=a[rng.choice(len(a),n,False)].double(); y=b[rng.choice(len(b),n,False)].double(); d=x.shape[1]; xx=(x@x.T/d+1)**3; yy=(y@y.T/d+1)**3; xy=(x@y.T/d+1)**3
        vals.append(float((xx.sum()-xx.diag().sum()+yy.sum()-yy.diag().sum())/(n*(n-1))-2*xy.mean()))
    return float(np.mean(vals)),float(np.std(vals))
def diversity(f,labels):
    return float(np.mean([torch.pdist(f[labels==i]).mean().item() for i in range(len(CLASSES))]))
def write_csv(path,rows,fields):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def evaluate():
    model,_=load_model('cnn'); data=load_data(); real,y=data['test']; rf,rp=features(model,real); y=y.numpy(); real_div=diversity(rf,y); cases=freeze_cases(); rows=[]; details=[]; correct={}; now=datetime.datetime.now(datetime.timezone.utc).isoformat(); protocol_hash=__import__('hashlib').sha256((ROOT/'protocol.json').read_bytes()).hexdigest()
    for path in sorted(OUT.glob('*.npz')):
        with np.load(path) as z:
            if 'cases' not in z: continue
            if not np.array_equal(z['cases'],cases): raise ValueError(f'Cas différents: {path}')
            tag=path.stem; labels=cases[:,1]; f,p=features(model,z['images']); ok=p==labels; correct[tag]=ok; per=[float(ok[labels==i].mean()) for i in range(len(CLASSES))]; k,ks=kid(rf,f); dv=diversity(f,labels)
            row=dict(variant=tag,date=now,protocol_sha256=protocol_hash,n=len(ok),accuracy=float(ok.mean()),cnn_real_accuracy=float((rp==y).mean()),coverage=sum(v>0 for v in per)/len(per),min_class_accuracy=min(per),diversity=dv,real_diversity=real_div,diversity_ratio=dv/max(real_div,1e-9),kid_cnn=k,kid_std=ks,train_seconds=float(z['train_seconds']),generation_seconds_100=float(z['seconds100']),train_device=str(z['train_device']),generation_device=str(z['device'])); row.update({f'acc_{c}':v for c,v in zip(CLASSES,per)}); rows.append(row)
            for (i,c,s),pred,good in zip(cases,p,ok): details.append(dict(variant=tag,case_id=int(i),seed=int(s),target=CLASSES[c],prediction=CLASSES[pred],correct=int(good)))
    if not rows: raise RuntimeError('Aucune génération à évaluer')
    write_csv(ROOT/'results.csv',rows,list(rows[0])); write_csv(OUT/'per_case.csv',details,list(details[0])); comparisons=[]
    for a,b in zip(MAIN,MAIN[1:]):
        if a in correct and b in correct:
            x,y=correct[a],correct[b]; comparisons.append(dict(before=a,after=b,improved=int((~x&y).sum()),degraded=int((x&~y).sum()),unchanged=int((x==y).sum())))
    write_csv(OUT/'comparisons.csv',comparisons,['before','after','improved','degraded','unchanged']); return rows

def human_material():
    """20 images équilibrées (4 réelles + 4 par niveau), ordre fixe aveugle."""
    from PIL import Image
    folder=OUT/'human'; folder.mkdir(exist_ok=True); rng=np.random.default_rng(901); x,y=load_data()['test']; entries=[]
    cats=[0,2,3,9]
    for c in cats:
        idx=int(rng.choice(np.flatnonzero(y.numpy()==c))); entries.append((x[idx].numpy(),'real',CLASSES[c]))
    for tag in MAIN:
        with np.load(OUT/(tag+'.npz')) as z:
            for c in cats:
                idx=int(rng.choice(np.flatnonzero(z['cases'][:,1]==c))); entries.append((z['images'][idx],tag,CLASSES[c]))
    rng.shuffle(entries); key=[]; html=['<html><meta charset="utf-8"><h1>Test à l’aveugle</h1><p>Pour chaque dessin, indiquer réel (R) ou généré (G). Reporter les réponses dans le questionnaire.</p>']
    for i,(img,tag,c) in enumerate(entries,1):
        name=f'Q{i:02d}'; Image.fromarray((255*(1-img.squeeze())).clip(0,255).astype('uint8')).resize((140,140),Image.Resampling.NEAREST).save(folder/(name+'.png')); key.append(dict(question=name,source=tag,category=c)); html.append(f'<div style="display:inline-block;margin:12px">{name}<br><img src="{name}.png"></div>')
    (folder/'index.html').write_text(''.join(html)+'</html>'); write_csv(OUT/'human_key.csv',key,['question','source','category']); path=OUT/'human_responses.csv'
    if not path.exists(): write_csv(path,[],['participant']+[k['question'] for k in key])
def human_score():
    key=list(csv.DictReader(open(OUT/'human_key.csv'))); responses=list(csv.DictReader(open(OUT/'human_responses.csv'))); valid=[r for r in responses if r['participant'] and all(r[k['question']].strip().upper() in ('R','G') for k in key)]; ids=[r['participant'] for r in valid]
    if len(set(ids))<10 or len(ids)!=len(set(ids)): raise ValueError('Au moins 10 participants distincts, réponses complètes R/G requises')
    rows=[]
    for tag in ['real']+MAIN:
        qs=[k['question'] for k in key if k['source']==tag]; vals=[r[q].strip().upper()=='R' for r in valid for q in qs]; rows.append(dict(source=tag,participants=len(valid),judgments=len(vals),judged_real=sum(vals)/len(vals)))
    write_csv(OUT/'human_results.csv',rows,list(rows[0])); return rows
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--human',action='store_true'); p.add_argument('--make-human',action='store_true'); args=p.parse_args(); print(evaluate());
    if args.make_human: human_material()
    if args.human: print(human_score())
