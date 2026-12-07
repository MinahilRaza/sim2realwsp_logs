HYPOTHESIS: The target handle/latch is much stiffer (more spring, damping or friction). At the first brush by the gripper in the matched episodes, handle_qpos moves 0.01-0.03 rad per step in training but about 5e-5 per step in the target, and the door hinge stays at exactly 0 instead of wobbling by about 1e-3. The policy then also pushes too weakly because its inputs drift (the eef sits further from the handle, and the fingers read more closed).

The first-difference table settles when and where the environments diverge. In 20 of 20 episodes the first difference appears simultaneously in handle_qpos, hinge and door_pos. The handle already moves in training at the first touch (ep 0: handle -0.010, -0.027, -0.042 per step) while in the target it barely moves, and the door is rigidly locked. This is a change in handle/latch physics and not in the robot or the observations. Now I'll check how much arm push the target handle actually needs. For each target episode I'll compute a push strength, the projection of the arm action onto the training mean contact action, and relate it to the handle rate and the final outcome. If episodes with train-like push strength turn the handle and open the door, a gain or cue fix on the policy side is sufficient. If even strong pushes barely move the handle, the arm limit is the bottleneck.

```python
import numpy as np, pandas as pd
ref = a_tr0[m_tr][:,:7].mean(0); refn = ref/np.dot(ref,ref)
def strength(A): return np.clip(A[...,:7],-1,1)@refn   # 1 = train-like mean contact push
S_tg = strength(A_tg); S_tr = strength(A_tr)
hq_abs_tg = np.abs(O_tg[...,13]); 
rows=[]
for e in range(20):
    w = (hq_abs_tg[e]>0.2)&(hq_abs_tg[e]<0.9)&(O_tg[e,:,6]<0.02)
    dist = np.linalg.norm(O_tg[e,:,10:13],axis=-1)
    rows.append(dict(ep=e, succ=int(tg['success'][e]), n_w=int(w.sum()), S_mean=S_tg[e,w].mean() if w.any() else np.nan,
                     dist=dist[w].mean() if w.any() else np.nan, hq_max=hq_abs_tg[e].max(), hinge_max=O_tg[e,:,6].max(),
                     ret=tg['episode_return'][e]))
dfe = pd.DataFrame(rows).round(3); print(dfe.to_string())
# handle rate vs push strength in TG and TR (steps with handle in 0.1..0.9, hinge<0.02), binned by strength
def rate(O):
    q = np.abs(O[...,13]); dq = np.zeros_like(q); dq[:,:-1] = q[:,1:]-q[:,:-1]; return dq
rt_tg = rate(O_tg); rt_tr = rate(O_tr)
def binned(S, rt, O, tag):
    q=np.abs(O[...,13]); m=(q>0.1)&(q<0.9)&(O[...,6]<0.02); m[:,-1]=False
    s=S[m]; r=rt[m]
    edges=[-2,0,0.25,0.5,0.75,1.0,3]
    out=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        k=(s>=lo)&(s<hi)
        out.append((tag,f'{lo}..{hi}',int(k.sum()), r[k].mean().round(4) if k.any() else None, np.median(r[k]).round(4) if k.any() else None))
    return out
for row in binned(S_tg,rt_tg,O_tg,'TG')+binned(S_tr,rt_tr,O_tr,'TR'): print(row)
```