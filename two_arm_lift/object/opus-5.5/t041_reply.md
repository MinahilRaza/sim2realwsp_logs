HYPOTHESIS: The target pot is about 20% larger: its body half-size is ~0.084 m instead of 0.07, and its handles sit 1.4 cm further out and 2.8 cm higher. The policy reaches for roughly the training absolute grasp location, so its fingers jam on the rim/loop and never close. When it does lift, it holds the pot at the training absolute height, which leaves the bottom only ~10-12 cm above the table.

The context was reset, so I am rebuilding the analysis state and re-verifying the key geometry before designing the edit. Run 40 compared some scaling factor c, but I no longer have its code, so I will recompute from scratch. This run checks three things:
- where the grip site sits relative to the handle (in the pot frame) at grasp in training,
- where it parks in target failures,
- how the hold height compares.

If training grasps happen at a fixed offset from the handle centre and target failures park about (-1.4 out, -2.8 up) off that offset, the "absolute set-point" hypothesis is confirmed.

```python
import numpy as np, pandas as pd, json, os, shutil
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
F = OBS_FIELDS
Otr, Atr, Ptr = tr['obs'], tr['actions'], tr['phases']; Otg, Atg, Ptg = tg['obs'], tg['actions'], tg['phases']
sd_tg = tg['seed']; S_tg = tg['success'].astype(bool); S_tr = tr['success'].astype(bool)
def sl(n): return F[n]
def potframe(O, r):
    # returns eef-handle offset in (out, lat, up) coordinates for robot r, plus out-dir
    h = O[..., sl('handle%d_xpos'%r)]; p = O[..., sl('pot_pos')]
    g2h = O[..., sl('gripper%d_to_handle%d'%(r,r))]
    d = (h-p)[..., :2]; out = d/np.linalg.norm(d, axis=-1, keepdims=True)
    lat = np.stack([-out[...,1], out[...,0]], -1)
    rel = -g2h
    return np.stack([(rel[...,:2]*out).sum(-1), (rel[...,:2]*lat).sum(-1), rel[...,2]], -1)
idx_tr = {int(s):i for i,s in enumerate(tr['seed'])}
mtr = np.array([idx_tr[int(s)] for s in sd_tg])
for r in (0,1):
    gf = tr['phase_first_step'][:, 2+r]
    rel_tr = potframe(Otr, r)
    at = np.array([rel_tr[e, gf[e]] for e in range(len(gf)) if gf[e]>=0])
    print(f"r{r} TRAIN rel at first grasp (out,lat,up) cm median", np.round(np.median(at,0)*100,2), "IQR", np.round(np.percentile(at,[25,75],0)*100,1).tolist())
    rel_tg = potframe(Otg, r)
    print(f"  TARGET succ rel median steps 40-80", np.round(np.median(rel_tg[S_tg,40:80].reshape(-1,3),0)*100,2),
          " TARGET fail rel median steps 40-80", np.round(np.median(rel_tg[~S_tg,40:80].reshape(-1,3),0)*100,2))
    print(f"  train-matched rel median steps 40-80", np.round(np.median(rel_tr[mtr][:,40:80].reshape(-1,3),0)*100,2))
# geometry
p0tr, p0tg = Otr[mtr,0], Otg[:,0]
print("pot z train/target", p0tr[:,2].mean().round(4), p0tg[:,2].mean().round(4))
sep = lambda O: np.linalg.norm(O[:,0,7:10]-O[:,0,10:13],axis=-1)
print("handle sep", sep(Otr[mtr]).mean().round(4), sep(Otg).mean().round(4), "handle z", Otr[mtr,0,9].mean().round(4), Otg[:,0,9].mean().round(4))
# hold height: pot centre z at last step
print("final pot z train succ median", np.median(Otr[S_tr,-1,2]).round(3), " target succ", np.round(Otg[S_tg,-1,2],3), " target fail", np.round(Otg[~S_tg,-1,2],3))
print("target seeds", sd_tg.tolist(), "succ", S_tg.astype(int).tolist())
print("first-phase target:\n", pd.DataFrame(tg['phase_first_step'], columns=list(tg['phase_names']), index=sd_tg).T)
```