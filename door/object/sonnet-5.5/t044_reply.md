HYPOTHESIS: In the target environment the handle (and latch) resists turning much more than in training, about 10x less handle motion per unit arm motion. The policy also pushes about 3x too weakly there, so the handle stalls at 0.75-1.07 rad before the latch releases.

The last run failed with the same syntax error as run 22. I had again put a stray `</br>` after the final line of the code block, so none of the analysis ran. This time the block ends on the last real line of code. The analysis is unchanged. I bin the recorded steps by handle angle for both environments and compare arm actions, gripper command, eef-to-handle distance and finger positions. If the target actions are weaker but point the same way as training, a gain edit on the turn pathway is justified. If the gripper or finger readings differ, an input-side fix is needed too.

```python
import numpy as np, pandas as pd
hq_i = OBS_FIELDS['handle_qpos'].start if hasattr(OBS_FIELDS['handle_qpos'],'start') else 13
hinge_i = OBS_FIELDS['hinge_qpos'].start
h2e = OBS_FIELDS['handle_to_eef_pos']
gq = OBS_FIELDS['gripper_qpos']
def stats(O, A, tag):
    hqv = np.abs(O[...,hq_i]); hing = O[...,hinge_i]
    d = np.linalg.norm(O[...,h2e], axis=-1)
    rows=[]
    bins=[(0,0.05),(0.05,0.3),(0.3,0.6),(0.6,0.9),(0.9,1.2),(1.2,1.7)]
    for lo,hi in bins:
        m=(hqv>=lo)&(hqv<hi)&(hing<0.02)
        if m.sum()==0: continue
        a=np.clip(A[m][:,:7],-1,1)
        rows.append(dict(env=tag,bin=f'{lo}-{hi}',n=int(m.sum()),dist=d[m].mean(),grip=A[m][:,7].mean(),
                         fing0=O[m][:,gq][:,0].mean(),fing1=O[m][:,gq][:,1].mean(),
                         absa=np.abs(a).mean(),**{f'a{j}':a[:,j].mean() for j in range(7)}))
    m=hing>=0.02
    if m.sum():
        a=np.clip(A[m][:,:7],-1,1)
        rows.append(dict(env=tag,bin='hinge>0.02',n=int(m.sum()),dist=d[m].mean(),grip=A[m][:,7].mean(),
                         fing0=O[m][:,gq][:,0].mean(),fing1=O[m][:,gq][:,1].mean(),absa=np.abs(a).mean(),**{f'a{j}':a[:,j].mean() for j in range(7)}))
    return pd.DataFrame(rows)
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
print(pd.concat([stats(O_tr,A_tr,'TR'),stats(O_tg,A_tg,'TG')]).round(3).to_string())
```