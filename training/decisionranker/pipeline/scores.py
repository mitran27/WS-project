"""Run 3 seeds with identical pools across teachers on CPU. Run from repository root."""
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from decisionranker.students import student as S
from decisionranker.config import load_config
from decisionranker.teachers.llmteach import pools_for

root=Path('work/round3')
out=root/'outputs'
out.mkdir(exist_ok=True)
torch.set_num_threads(1)
data=torch.load(root/'numeric.pt',map_location='cpu',weights_only=True,mmap=True)
local=torch.load(root/'local.pt',weights_only=True)
tr=data['qtrain']
w=SimpleNamespace(z=tr['z'],valid=tr['m'],count=tr['count'],dim=1024)
views={}
cfg=load_config("inference/decisionranker/configs/pilot.toml")
tag='ettin-reranker-400m-v1-L512'
for name in local['splits']:
    targets=S.teacher_windows(cfg,name)
    pools=dict(pools_for(cfg,name,tag,None))
    assert all(pools[q]==targets[q][0] for q in pools)
    a=data[name]
    views[name]={'z':a['z'].gather(1,a['ix']),'valid':a['m'].gather(1,a['ix'])}
print("Verified exact stable windows on all splits")
for arm in ('jev','gemini','mix','labels','shuffled'):
    for seed in S.SEEDS:
        where=out/f'g0-{arm}-{seed}.npz'
        if where.exists(): continue
        model=S.fit_student('g0',arm if arm in ('labels','shuffled') else 'teacher',w,tr.get(arm,tr['mix']),seed,lambda s:None)
        torch.save(model.state_dict(),out/f'g0-{arm}-{seed}.pt')
        result={k:S.predict(model,v).numpy() for k,v in views.items()}
        np.savez(where,**result)
        print('done',where,flush=True)
