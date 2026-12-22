"""Produce a text-free experiment package. Run at project root, after cache transfer."""
import os
from pathlib import Path
import numpy as np
import torch
from decisionranker.config import load_config
from decisionranker.heads import dense as D
from decisionranker.students import student as S
from decisionranker.core.decide import fit_platt_raw

os.environ["RERANK_Q_MMAP"]="1"
torch.set_num_threads(1)
root=Path('work/round3')
root.mkdir(parents=True,exist_ok=True)
cfg=load_config('inference/decisionranker/configs/pilot.toml')
tag='ettin-reranker-400m-v1-L512'
cdir=cfg.work/'features'/tag
names=('dl22','dl23','dl21','seldev')
assert D.TRAIN==names[:2] and not set(names)&set(D.TEST)

def targets(name,ids):
    targets={}
    for a in ('jev','gemini'):
        with np.load(cfg.work/'teachers'/a/(name+'.npz')) as f:
            by={q:i for i,q in enumerate(f['qid'])}
            targets[a]=torch.from_numpy(f['probs'][[by[q] for q in ids]]).float()
    targets['mix']=(targets['jev']+targets['gemini'])*.5
    for t in targets.values():
        assert torch.isfinite(t).all() and (t>=0).all() and torch.allclose(t.sum(1),torch.ones(len(t)))
    return targets

def main():
    c=S.Cache(cdir/'calib')
    A,B=fit_platt_raw(c.r,(c.grades>=1).astype('f'))
    raw=np.load(cdir/'qtrain'/'scores.npy')
    mu,sd=float(raw.mean()),float(raw.std())
    w,teacher,drop=S.train_set(cfg,tag,'qtrain',mu,sd,True)
    assert drop==1 and len(w.qids)==11991
    tr=targets('qtrain',w.qids)
    assert torch.equal(teacher,tr['mix']) and torch.isfinite(w.vec).all()
    tr.update(x=w.vec,z=w.z,m=w.valid,count=w.count)
    tr['labels']=torch.nn.functional.one_hot(w.count,10).float()
    pools={k:D.Split(cfg,tag,k) for k in names}
    ref0={k:A*s.r+B for k,s in pools.items()}
    offset,shift=D.fit_offset(ref0,pools),D.fit_shift3(ref0,pools)
    assert np.isfinite([A,B,offset,shift]).all()
    print('fitted calibration',A,B,offset,shift)
    numeric=dict(qtrain=tr)
    local={}
    for k,s in pools.items():
        assert not set(s.qids)&set(w.qids)
        tw=S.teacher_windows(cfg,k)
        indices=[]
        for q,pids in zip(s.qids,s.pids):
            pos={p:j for j,p in enumerate(pids)}
            idx=[pos[p] for p in tw[q][0]]
            assert len(set(idx))==len(idx)==32
            indices.append(idx)
        ix=torch.tensor(indices)
        print(k,'count',len(ix),'window membership differences',int((ix.sort(1).values!=torch.arange(32)).any(1).sum()))
        part=dict(x=s.feats.half(),m=s.valid,r=s.r,z=(s.r-mu)/sd,ix=ix,off=ref0[k]+offset)
        assert torch.isfinite(part['x']).all()
        local[k]=dict(shift=ref0[k]+shift,rel=s.rel,judged=s.judged,n_rel=s.n_rel,valid=s.valid,qids=s.qids)
        if k in D.TRAIN:
            part.update(rel=s.rel,judged=s.judged,n_rel=s.n_rel,**targets(k,s.qids))
        if k=='seldev':
            local[k].update(targets(k,s.qids))
        numeric[k]=part
    torch.save(dict(splits=local,calibration=[float(i) for i in (A,B,offset,shift,mu,sd)]),root/'local.pt')
    torch.save(numeric,root/'numeric.pt')
    print('saved numeric', (root/'numeric.pt').stat().st_size)
if __name__=='__main__':
    main()
