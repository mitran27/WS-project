"""Standalone validation-only GPU worker. No network calls, raw text, identifiers, test rows or validation labels."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self,dim,width,depth):
        super().__init__()
        self.inp=nn.Sequential(nn.LayerNorm(dim+1),nn.Linear(dim+1,width),nn.GELU())
        layer=nn.TransformerEncoderLayer(width,4 if width==64 else 8,4*width,dropout=0.,batch_first=True,norm_first=True)
        self.body=nn.TransformerEncoder(layer,depth,enable_nested_tensor=False)
        self.count=nn.Linear(width+1,10)
        self.delta=nn.Linear(width,1)
        self.shift=nn.Linear(width,1)
        for module in (self.delta,self.shift):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)
    def forward(self,x,z,m,pretrain):
        h=self.inp(torch.cat([x.float(),(z*m).unsqueeze(-1)],-1))
        h=self.body(h,src_key_padding_mask=~m)
        n=m.sum(1,keepdim=True).float()
        pooled=(h*m.unsqueeze(-1)).sum(1)/n.clamp_min(1)
        if pretrain:
            return self.count(torch.cat([pooled,n.log1p()],1)).float()
        return (self.delta(h).squeeze(-1)+self.shift(pooled)).float()

def tails(t):
    return t.flip(1).cumsum(1).flip(1)[:,1:]

def teacher_loss(p,t):
    # p and t refer to the very same 32 pairs. Keep exact mass for counts 0..8, complement for 9+.
    a=torch.zeros((len(p),9),device=p.device,dtype=p.dtype)
    a[:,0]=1.
    for u in p.unbind(1):
        a=a+(F.pad(a[:,:-1],(1,0))-a)*u[:,None]
    return (1-a.cumsum(1)-tails(t)).square().mean()

def dense_loss(lg,b,arm):
    m,j,y=b['m'],b['judged'],b['rel'].float()
    p=lg.sigmoid()*m
    loss=(F.binary_cross_entropy_with_logits(lg,y,reduction='none')*j).sum(1)/j.sum(1).clamp_min(1)
    loss=loss+(p.sum(1).log1p()-b['n_rel'].log1p()).square()
    none=(F.logsigmoid(-lg)*m).sum(1)
    loss=loss+torch.where(b['n_rel']>0,-torch.log((-none.expm1()).clamp_min(1e-30)),-none)
    return loss.mean()+(.5*teacher_loss(p.gather(1,b['ix']),b[arm]) if arm else 0.)

def batches(n,size,steps,seed):
    rng=np.random.default_rng(seed)
    return torch.from_numpy(np.stack([rng.choice(n,size,replace=False) for _ in range(steps)])).to(device)

def pretrain(model,arm,seed,large):
    tr=data['qtrain']
    y=tr.get(arm,tr['mix'])
    if arm=='shuffled':
        y=y[torch.from_numpy(np.random.default_rng(1000+seed).permutation(len(y))).to(device)]
    lr=1e-4 if large else (1e-3 if model.inp[1].out_features==64 else 3e-4)
    steps=3 if smoke else (2*((len(y)+31)//32) if large else 1000)   # heavy: two passes at batch 32
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    model.train()
    for step,idx in enumerate(batches(len(y),32 if large else 64,steps,seed),1):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=gpu):
            logits=model(tr['x'][idx],tr['z'][idx],tr['m'][idx],True)
        loss=F.cross_entropy(logits,y[idx])
        loss.backward()
        if large: nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step in (1,steps//2,steps):
            assert torch.isfinite(loss)
            print("pre",step,round(loss.item(),5),round(time.monotonic()-start,1),flush=True)

@torch.no_grad()
def predict(model,dense):
    model.eval()
    output={}
    for name in (('dl21','seldev') if dense else ('dl22','dl23','dl21','seldev')):
        b=data[name]
        pred=[]
        for i in range(0,len(b['x']),64):
            idx=slice(i,i+64)
            x,z,m=b['x'][idx],b['z'][idx],b['m'][idx]
            if not dense:
                ix=b['ix'][idx]
                x=x.gather(1,ix[:,:,None].expand(-1,-1,x.size(-1)))
                z,m=z.gather(1,ix),m.gather(1,ix)
            a=model(x,z,m,not dense)
            pred.append((b['off'][idx]+a).sigmoid()*m if dense else a.softmax(1))
        y=torch.cat(pred)
        assert torch.isfinite(y).all()
        output[name]=y.cpu().numpy()
    model.train()
    return output

def fit(kind,arm,seed):
    heavy=kind=='heavy'
    size,depth={'heavy':(1024,4),'direct':(512,3),'g2':(64,1),'wide':(256,2)}[kind]
    if smoke: size,depth=32,1
    torch.manual_seed(seed)
    model=Attention(data['qtrain']['x'].shape[-1],size,depth).to(device)
    print("start",kind,arm,seed,sum(a.numel() for a in model.parameters()),flush=True)
    if kind in ('g2','wide') or (heavy and arm!='scratch'):
        pretrain(model,arm,seed,heavy)
    if kind in ('g2','wide'):
        out=predict(model,False)
        out['_state']={k:v.detach().half().cpu() for k,v in model.state_dict().items()}
        return out
    result={'_state_pre':{k:v.detach().float().cpu().clone() for k,v in model.state_dict().items()}}
    reps=list(model.inp.parameters())+list(model.body.parameters())
    readout=list(model.delta.parameters())+list(model.shift.parameters())
    for v in reps: v.requires_grad_(not heavy)
    opt=torch.optim.AdamW([dict(params=reps,lr=3e-6 if heavy else 1e-4),dict(params=readout,lr=3e-5 if heavy else 1e-4)],weight_decay=.01)
    stops=(1,2,3) if smoke else ((50,100,300) if heavy else (100,300,500))
    for step,idx in enumerate(batches(len(train['m']),8,stops[-1],seed),1):
        if heavy and step==stops[0]+1:
            for v in reps: v.requires_grad_(True)
        opt.zero_grad(set_to_none=True)
        b={k:v[idx] for k,v in train.items()}
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=gpu):
            delta=model(b['x'],b['z'],b['m'],False)
        loss=dense_loss(b['off']+delta,b,None if heavy or arm=='human' else arm)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step in stops:
            assert torch.isfinite(loss)
            print('dense',step,round(loss.item(),5),round(time.monotonic()-start,1),flush=True)
            result.update({f'{k}_{step}':v for k,v in predict(model,True).items()})
            result[f'_state_{step}']={k:v.detach().float().cpu().clone() for k,v in model.state_dict().items()}
    result['_state']={k:v.detach().half().cpu() for k,v in model.state_dict().items()}
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--kinds',nargs='+',default=['direct','heavy','g2','wide'])
    parser.add_argument('--arms',nargs='+')
    parser.add_argument('--seeds',nargs='+',type=int,default=[13,14,15])
    parser.add_argument('--out')
    args=parser.parse_args()
    smoke=args.smoke
    gpu=not(smoke or args.cpu)
    device='cuda' if gpu else 'cpu'
    torch.set_num_threads(1 if smoke else 3)
    if gpu:
        print(torch.cuda.get_device_name(),torch.__version__,flush=True)
        assert torch.cuda.is_bf16_supported()
        torch.set_float32_matmul_precision('high')
    base=Path('work/round3')   # data folder: numeric.pt from prepare.py (run from the repo root)
    output=base/('smoke' if smoke else (args.out or 'outputs'))
    output.mkdir(exist_ok=True)
    data=torch.load(base/'numeric.pt',map_location='cpu',weights_only=True,mmap=True)
    for name,b in data.items():
        for k,v in b.items():
            if smoke: v=v[:128]
            b[k]=v.to(device)
        if name!='qtrain' and torch.any(~b['m']):
            b['z']=b['z']*b['m']
    train={k:torch.cat([data[a][k] for a in ('dl22','dl23')]) for k in data['dl22']}
    start=time.monotonic()
    for kind in args.kinds:
        arms={'heavy':['scratch','mix','labels'],'direct':['human','jev','gemini','mix'],'g2':['mix','labels','shuffled','jev','gemini'],'wide':['mix','labels','shuffled']}[kind]
        for arm in arms:
            if args.arms and arm not in args.arms: continue
            for seed in ([13] if smoke else args.seeds):
                path=output/f'{kind}-{arm}-{seed}.npz'
                if path.exists(): continue
                result=fit(kind,arm,seed)
                np.savez(path,**{k:v for k,v in result.items() if not k.startswith('_')})
                torch.save({k:v for k,v in result.items() if k.startswith('_')},output/f'{kind}-{arm}-{seed}.pt')
                print('done',path.name,round(time.monotonic()-start,2),flush=True)
