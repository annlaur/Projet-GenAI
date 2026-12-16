"""QuickDraw: code commun, modèles et entraînement. Python 3.10+ / PyTorch."""
import json, time, random, urllib.request, os, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'protocol.json').read_text()); CLASSES=P['classes']; C=len(CLASSES); D=P['latent_dim']
DATA=ROOT/'data'; MODELS=ROOT/'models'; OUT=ROOT/'outputs'
for p in (DATA,MODELS,OUT): p.mkdir(exist_ok=True)
DEVICE=torch.device('cuda' if torch.cuda.is_available() and os.getenv('FORCE_CPU')!='1' else 'cpu')
torch.set_num_threads(min(4,os.cpu_count() or 1))
def seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def prepare():
    target=DATA/'splits.npz'
    if target.exists(): return load_data()
    rng=np.random.default_rng(P['data_seed']); parts={k:[] for k in ('train','val','test')}; labels={k:[] for k in parts}
    for i,name in enumerate(CLASSES):
        path=DATA/(name+'.npy')
        if not path.exists():
            tmp=path.with_suffix('.tmp'); urllib.request.urlretrieve('https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/'+name+'.npy',tmp); tmp.rename(path)
        arr=np.load(path,mmap_mode='r',allow_pickle=False); idx=rng.choice(len(arr),P['per_class'],replace=False); start=0
        for k,n in zip(parts,P['split']):
            parts[k].append(np.asarray(arr[idx[start:start+n]],dtype=np.uint8).reshape(-1,1,28,28)); labels[k].append(np.full(n,i)); start+=n
    np.savez_compressed(target,**{k:np.concatenate(v) for k,v in parts.items()},**{k+'_y':np.concatenate(v) for k,v in labels.items()})
    return load_data()

def load_data():
    with np.load(DATA/'splits.npz') as z: return {k:(torch.from_numpy(z[k]).float()/255,torch.from_numpy(z[k+'_y']).long()) for k in ('train','val','test')}

def freeze_cases():
    path=ROOT/'cases.csv'; lines=['case_id,label,seed']+[f'{c*P["samples_per_class"]+i},{c},{P["generation_seed_base"]+c*P["samples_per_class"]+i}' for c in range(C) for i in range(P['samples_per_class'])]; content='\n'.join(lines)+'\n'
    if path.exists() and path.read_text()!=content: raise ValueError('Liste de cas modifiée')
    path.write_text(content); return np.loadtxt(path,delimiter=',',skiprows=1,dtype=np.int64)

def hot(y,n=C): return F.one_hot(y,n).float()
class CNN(nn.Module):
    def __init__(self):
        super().__init__(); self.conv=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2)); self.feat=nn.Linear(32*7*7,64); self.head=nn.Linear(64,C)
    def features(self,x): return F.relu(self.feat(self.conv(x).flatten(1)))
    def forward(self,x): return self.head(self.features(x))
class VAE(nn.Module):
    def __init__(self):
        super().__init__(); self.enc=nn.Sequential(nn.Linear(784+C,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU()); self.mu=nn.Linear(128,D); self.lv=nn.Linear(128,D); self.dec=nn.Sequential(nn.Linear(D+C,128),nn.ReLU(),nn.Linear(128,256),nn.ReLU(),nn.Linear(256,784))
    def encode(self,x,y):
        h=self.enc(torch.cat([x.flatten(1),hot(y)],1)); return self.mu(h),self.lv(h).clamp(-10,10)
    def decode(self,z,y): return self.dec(torch.cat([z,hot(y)],1)).reshape(-1,1,28,28)
    def forward(self,x,y):
        m,v=self.encode(x,y); return self.decode(m+torch.randn_like(m)*torch.exp(.5*v),y),m,v

def vae_loss(logits,x,m,v):
    # ELBO négative calculée explicitement (sans bibliothèque VAE).
    rec=F.softplus(logits)-x*logits
    kl=-.5*(1+v-m.square()-v.exp()).sum(1)
    return (rec.flatten(1).sum(1)+kl).mean()
class GAN(nn.Module):
    def __init__(self):
        super().__init__(); self.gen=nn.Sequential(nn.Linear(D+C,128),nn.LeakyReLU(.2),nn.Linear(128,256),nn.LeakyReLU(.2),nn.Linear(256,784),nn.Sigmoid()); self.dis=nn.Sequential(nn.Linear(784+C,256),nn.LeakyReLU(.2),nn.Linear(256,128),nn.LeakyReLU(.2),nn.Linear(128,1))
    def generate(self,z,y): return self.gen(torch.cat([z,hot(y)],1)).reshape(-1,1,28,28)
    def score(self,x,y): return self.dis(torch.cat([x.flatten(1),hot(y)],1))
class Denoiser(nn.Module):
    def __init__(self,latent=False):
        super().__init__(); self.latent=latent; self.emb=nn.Embedding(C+1,24); self.time=nn.Embedding(P['diffusion_steps'],24)
        if latent: self.net=nn.Sequential(nn.Linear(D+48,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,D))
        else:
            self.inp=nn.Conv2d(1,24,3,padding=1); self.down=nn.Conv2d(24,32,4,2,1); self.cond=nn.Linear(48,32); self.mid=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU()); self.up=nn.ConvTranspose2d(32,24,4,2,1); self.final=nn.Sequential(nn.Conv2d(48,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,1,3,padding=1))
    def forward(self,x,t,y):
        h=torch.cat([self.emb(y),self.time(t)],1)
        if self.latent:return self.net(torch.cat([x,h],1))
        a=F.silu(self.inp(x)); b=F.silu(self.down(a)+self.cond(h)[:,:,None,None]); b=self.mid(b)+b; return self.final(torch.cat([self.up(b),a],1))

def schedule(device):
    # cosine cumulative schedule, implemented with torch tensor operations
    t=torch.linspace(0,1,P['diffusion_steps']+1,device=device); f=torch.cos((t+.008)/1.008*torch.pi/2).square(); betas=(1-f[1:]/f[:-1]).clamp(.0001,.999); return (1-betas).cumprod(0)
def diffusion_loss(model,x,y):
    t=torch.randint(0,P['diffusion_steps'],(len(x),),device=x.device); a=schedule(x.device)[t].reshape((-1,)+(1,)*(x.ndim-1)); e=torch.randn_like(x); noisy=a.sqrt()*x+(1-a).sqrt()*e; yc=torch.where(torch.rand(len(x),device=x.device)<.1,C,y); return F.mse_loss(model(noisy,t,yc),e)

def sync():
    if DEVICE.type=='cuda': torch.cuda.synchronize()
def model_for(name): return {'cnn':CNN,'vae':VAE,'gan':GAN,'ddpm':lambda:Denoiser(False),'latent':lambda:Denoiser(True)}[name]()
def load_model(name):
    ck=torch.load(MODELS/(name+'.pt'),map_location=DEVICE,weights_only=True); m=model_for(name).to(DEVICE); m.load_state_dict(ck['state']); m.eval(); return m,ck

def train(name,data,max_seconds=None,epochs=None):
    seed(P['train_seed']); max_seconds=min(P['max_seconds'],max_seconds or P['max_seconds']); epochs=epochs or P['epochs'][name]; sync(); start=time.monotonic(); model=model_for(name).to(DEVICE); x,y=data['train']; extra={}
    if name=='latent':
        vae,_=load_model('vae'); zs=[]
        with torch.no_grad():
            for xb,yb in DataLoader(TensorDataset(x,y),batch_size=256):
                zs.append(vae.encode(xb.to(DEVICE),yb.to(DEVICE))[0].cpu())
        x=torch.cat(zs); mean=x.mean(0); std=x.std(0).clamp_min(.01); x=(x-mean)/std; extra={'mean':mean,'std':std}
    loader=DataLoader(TensorDataset(x,y),batch_size=P['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(P['train_seed']))
    opt=torch.optim.Adam(model.parameters(),lr=.001 if name in ('cnn','vae') else .0003)
    if name=='gan': opt=torch.optim.Adam(model.gen.parameters(),lr=.0002,betas=(.5,.999)); od=torch.optim.Adam(model.dis.parameters(),lr=.0002,betas=(.5,.999))
    history=[]; best=-1.; best_state=None; steps=0
    for ep in range(epochs):
        model.train(); losses=[]
        for xb,yb in loader:
            if time.monotonic()-start>=max_seconds: break
            xb,yb=xb.to(DEVICE),yb.to(DEVICE)
            if name=='gan':
                z=torch.randn(len(xb),D,device=DEVICE); fake=model.generate(z,yb); od.zero_grad(); ld=F.softplus(-model.score(xb,yb)).mean()+F.softplus(model.score(fake.detach(),yb)).mean(); ld.backward(); od.step(); opt.zero_grad(); loss=F.softplus(-model.score(fake,yb)).mean()
            else:
                opt.zero_grad()
                if name=='cnn': loss=F.cross_entropy(model(xb),yb)
                elif name=='vae': loss=vae_loss(*((lambda a:(a[0],xb,a[1],a[2]))(model(xb,yb))))
                else: loss=diffusion_loss(model,xb*2-1 if name=='ddpm' else xb,yb)
            loss.backward(); opt.step(); losses.append(loss.item()); steps+=1
        if not losses: break
        row={'epoch':ep+1,'loss':float(np.mean(losses))}
        if name=='cnn':
            model.eval(); vx,vy=data['val']; preds=[]
            with torch.no_grad():
                for batch in vx.split(256): preds.append(model(batch.to(DEVICE)).argmax(1).cpu())
            acc=(torch.cat(preds)==vy).float().mean().item(); row['val_accuracy']=acc
            if acc>best: best=acc; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        history.append(row); print(name,row,flush=True)
        if time.monotonic()-start>=max_seconds: break
    if not steps: raise RuntimeError('Aucune mise à jour effectuée')
    sync(); elapsed=time.monotonic()-start; ck={'state':best_state if best_state is not None else model.state_dict(),'seconds':elapsed,'device':str(DEVICE),'history':history,'steps':steps,**extra}; torch.save(ck,MODELS/(name+'.pt')); return ck

@torch.no_grad()
def sample_diff(model,z,y,steps,method,gens,guidance=None):
    a=schedule(z.device); times=torch.linspace(len(a)-1,0,steps).round().long().tolist(); g=P['guidance'] if guidance is None else guidance
    for i,t in enumerate(times):
        prev=times[i+1] if i+1<len(times) else -1; tt=torch.full_like(y,t); e0,e1=model(torch.cat([z,z]),torch.cat([tt,tt]),torch.cat([torch.full_like(y,C),y])).chunk(2); e=e0+g*(e1-e0); at=a[t]; ap=a[prev] if prev>=0 else torch.ones_like(at); x0=(z-(1-at).sqrt()*e)/at.sqrt()
        if not model.latent: x0=x0.clamp(-1,1); e=(z-at.sqrt()*x0)/(1-at).sqrt()
        sigma=((1-ap)/(1-at)*(1-at/ap)).clamp_min(0).sqrt() if method=='ddpm' else torch.zeros_like(at)
        z=ap.sqrt()*x0+(1-ap-sigma.square()).clamp_min(0).sqrt()*e
        if method=='ddpm' and prev>=0: z=z+sigma*torch.stack([torch.randn(z.shape[1:],generator=r,device=z.device) for r in gens])
    return z

@torch.no_grad()
def generate(name,cases,method='ddim',steps=None,batch_size=100):
    model,ck=load_model(name); steps=steps or P['main_steps']; result=[]; times=[]; vae=load_model('vae')[0] if name=='latent' else None
    for block in np.array_split(cases,max(1,int(np.ceil(len(cases)/batch_size)))):
        y=torch.as_tensor(block[:,1],device=DEVICE); gens=[torch.Generator(device=DEVICE).manual_seed(int(s)) for s in block[:,2]]; shape=(1,28,28) if name=='ddpm' else (D,); sync(); start=time.monotonic(); z=torch.stack([torch.randn(shape,generator=r,device=DEVICE) for r in gens]);
        if name=='vae': x=model.decode(z,y).sigmoid()
        elif name=='gan': x=model.generate(z,y)
        else:
            z=sample_diff(model,z,y,steps,method,gens)
            x=(z+1)/2 if name=='ddpm' else vae.decode(z*ck['std'].to(DEVICE)+ck['mean'].to(DEVICE),y).sigmoid()
        result.append(x.clamp(0,1).cpu()); sync(); times.append(time.monotonic()-start)
    return torch.cat(result),sum(times),times

def run_generation(name,method='ddim',steps=None):
    cases=freeze_cases(); steps=steps or P['main_steps']; tag=name if name in ('vae','gan') else f'{name}_{method}_{steps}'; x,seconds,times=generate(name,cases,method,steps); ck=torch.load(MODELS/(name+'.pt'),map_location='cpu',weights_only=True); np.savez_compressed(OUT/(tag+'.npz'),images=x.numpy(),cases=cases,seconds=seconds,seconds100=seconds*100/len(cases),train_seconds=ck['seconds'],device=str(DEVICE),train_device=ck['device']); return tag
