HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

closure_trace returns per-step (t, a7, opening mm, relz cm, lateral cm, |vel|), so I can dissect the "high" closures directly. For each target-plant (d2) probe episode with best_1 and orig, I'll take the 12 steps before the first closure below 50 mm. I'll measure the share of closing commands (a7 > 0), the number of on/off switches (pulsing) and the relz where the closing run started. I'll compare these with "good" closures on the train plant with orig. If high closures are sustained close runs starting at relz ≈ 9 cm, the policy is deliberately grasping too high, an anticipation issue tied to the slow descent. If they are mostly pulses, the remaining problem is delay-induced over-closure.

```python
def closure_anatomy(Wd, plant, eps=range(100)):
    JM, d, fk = plant
    res_ = []
    for e in eps:
        tr_ = closure_trace(Wd, e, JM, d, fk, MAPS100[e])
        op = tr_[:, 2]; relz = tr_[:, 3]; lat = tr_[:, 4]; a7 = tr_[:, 1]
        pk = np.where(op > 70)[0]
        if len(pk) == 0: continue
        idx = [i for i in range(pk[0], len(op)) if op[i] < 50 and lat[i] < 4]
        if not idx: continue
        i1 = idx[0]; w = a7[max(i1-12, 0):i1+1]
        cls = 'good' if (relz[i1] < 7.5 and lat[i1] < 2.5) else ('high' if relz[i1] >= 7.5 else 'offset')
        # start of last continuous a7>0 run before closure
        j = i1
        while j > 0 and a7[j-1] > 0: j -= 1
        res_.append((e, cls, (w > 0).mean(), int(np.sum(np.diff((w > 0).astype(int)) != 0)), relz[j], relz[i1], i1 - j, tr_[i1, 5]))
    return pd.DataFrame(res_, columns=['e','cls','frac_close12','switches12','relz_runstart','relz_close','runlen','vel'])
pl_tg = plants_y['tg d2']; pl_tr = plants_y['train']
A_b1 = closure_anatomy(best1, pl_tg); A_o = closure_anatomy(W, pl_tg); A_otr = closure_anatomy(W, pl_tr)
for nm, A_ in [('best_1 tg', A_b1), ('orig tg', A_o), ('orig train', A_otr)]:
    print(nm); print(A_.groupby('cls')[['frac_close12','switches12','relz_runstart','relz_close','runlen','vel']].median().round(2).assign(n=A_.groupby('cls').size()))
```