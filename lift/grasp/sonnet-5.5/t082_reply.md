HYPOTHESIS: The target differs only in contact physics (most likely lower finger/cube friction or a heavier cube), so grasps slip and drop more often, and the policy cannot see this; I still need to pin down which parameter changed.

Run 80 showed that the persistent bad states in the target are the "closed-on-nothing" and tilted-pinch states, while transient ones resolve on their own. Before committing to the gated-override plan, I want direct physical evidence of what changed in contact. I will compare matched train and target episodes during the hold phase: finger opening, cube height relative to the eef, and slip drift. If the cube sinks relative to the fingers faster in the target, that points to friction. If the finger opening differs, that points to stiffness or cube size effects. If nothing differs in hold between matched clean grasps, the failures are mostly stochastic contact outcomes and the edit should focus on grasp quality. This one block checks that the arrays still exist and prints the hold-phase comparison for the 20 matched episodes.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print([k for k in globals().keys() if k.startswith(('TR_','TG_'))])
F = OBS_FIELDS
cz_tr = TR_O[:20,:,2]; cz_tg = TG_O[:,:,2]
ez_tr = TR_O[:20,:,F['eef_pos']][:,:,2]; ez_tg = TG_O[:,:,F['eef_pos']][:,:,2]
gq = F['gripper_qpos']
fs_tr = (TR_O[:20,:,gq][:,:,0]-TR_O[:20,:,gq][:,:,1])*1000
fs_tg = (TG_O[:,:,gq][:,:,0]-TG_O[:,:,gq][:,:,1])*1000
rel_tr = cz_tr-ez_tr; rel_tg = cz_tg-ez_tg

def first(c):
    i = np.where(c>0.84)[0]
    return i[0] if len(i) else -1

def hold(cz, rel, fs, t):
    if t<0 or t+60>=500:
        return np.array([np.nan]*4)
    w = slice(t+10,t+60)
    return np.array([rel[w].mean()*100, (rel[t+60]-rel[t+10])*100, fs[w].mean(), cz[w].mean()])

print("ep | t_lift tr,tg | train: rel(cm), drift(cm), fs(mm), cz | target: same")
rows_tr, rows_tg = [], []
for e in range(20):
    t1, t2 = first(cz_tr[e]), first(cz_tg[e])
    h1 = hold(cz_tr[e], rel_tr[e], fs_tr[e], t1)
    h2 = hold(cz_tg[e], rel_tg[e], fs_tg[e], t2)
    rows_tr.append(h1); rows_tg.append(h2)
    print(e, t1, t2, h1, h2)
rows_tr = np.array(rows_tr); rows_tg = np.array(rows_tg)
ok = ~np.isnan(rows_tr).any(1) & ~np.isnan(rows_tg).any(1)
print("n both held:", ok.sum())
print("mean train", rows_tr[ok].mean(0), "mean target", rows_tg[ok].mean(0))
print("mean diff (tg-tr)", (rows_tg[ok]-rows_tr[ok]).mean(0), "sd", (rows_tg[ok]-rows_tr[ok]).std(0))
```