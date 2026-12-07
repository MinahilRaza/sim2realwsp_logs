HYPOTHESIS: unknown. The target is slower and less successful than training (17/20 vs 18/20 on the matched episodes), and the failing episodes are different ones, so the cause is probably a dynamics difference that shows up in the handle and pull phases.

Success in the target is 85% against 94% in training. The matched first 20 training episodes score 90%, and the target return is lower (315 vs 341). The target is slower: handle angle at t=100 is 0.52 vs 0.61, and hinge angle at t=200 is 0.28 vs 0.32. The joint response to commanded actions is the same in both environments (per-joint gains 0.12, 0.13, …), so the arm controller itself is unchanged. The target episodes that fail (1, 5, 14) all succeed in training, so something environment-specific hurts them. Next I'll compare matched episodes field by field to find where the target first departs from training and which observable is involved, and look at the three failing episodes in detail.

```python
import numpy as np, pandas as pd
O_tr = tr['obs'][:20]; O_tg = tg['obs']
A_tr = tr['actions'][:20]; A_tg = tg['actions']
sd = np.sqrt(NORM['obs_var']) if isinstance(NORM, dict) and 'obs_var' in NORM else tr['obs'].reshape(-1,64).std(0)
# divergence in observations over time
diff = O_tg - O_tr
rows=[]
for name, sl in F.items():
    d = diff[:,:,sl]; s = tr['obs'][:,:,sl].reshape(-1, d.shape[-1]).std(0)+1e-9
    z = np.abs(d)/s
    rows.append((name, z[:,:10].mean(), z[:,10:30].mean(), z[:,30:60].mean(), z[:,60:120].mean(), z[:,120:].mean()))
print(pd.DataFrame(rows, columns=['field','t0-10','10-30','30-60','60-120','120+']).round(3).to_string())
# action divergence
dz = np.abs(A_tg-A_tr)
print('action |diff| by dim, t windows')
for lo,hi in [(0,10),(10,30),(30,60),(60,120),(120,500)]:
    print(lo,hi, dz[:,lo:hi].mean((0,1)).round(3))
# failing target eps
for e in [1,5,14]:
    h = O_tg[e,:,F['hinge_qpos']][0]; hq=O_tg[e,:,F['handle_qpos']][0]
    dist=np.linalg.norm(O_tg[e,:,F['handle_to_eef_pos']],axis=0)
    ht = O_tr[e,:,F['hinge_qpos']][0]; hqt=O_tr[e,:,F['handle_qpos']][0]
    print('ep',e,'TARGET hinge@[100,150,200,300,499]',h[[100,150,200,300,499]].round(3),'handle',hq[[50,100,150,200,300,499]].round(2),'dist',dist[[100,200,300,499]].round(3))
    print('     TRAIN  hinge',ht[[100,150,200,300,499]].round(3),'handle',hqt[[50,100,150,200,300,499]].round(2))
    print('     grip a7 tgt', A_tg[e,[50,100,150,200,300,499],7].round(2),'train', A_tr[e,[50,100,150,200,300,499],7].round(2))
```