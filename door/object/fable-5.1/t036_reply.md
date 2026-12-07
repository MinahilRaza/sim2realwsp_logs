HYPOTHESIS: the policy uses its free finger (finger 2 = its own gripper target read back through obs 61) as a phase memory; in the target the lagging spring-loaded lever shifts the hand slightly ahead of the lever tip and the gripper set-point toward closed, so this memory drifts into "pull" while the handle is only ~1 rad turned, the push collapses and the handle springs back.

The finger→push mediation is spread over dozens of first-layer units (28 units for half the effect), so there is no small unit set to edit; the practical levers are (i) the a7 output (shifting the gripper set-point toward open, which keeps the phase memory in "turn") and (ii) whole input columns. Restoring finger 2 alone on target states brings a[3] back to 0.91 but a[1] (the main downward push) only partially, so I will attribute the a[1] and a[0] gaps over all target turn states against hq-matched training states of the same episode to see which other inputs hold back the downward push, and check whether they are consequences of the slip (hand offset) or independent cues.

```python
def swap_attrib_all(out_idx, eps=range(20), step=4):
    res=[]; base=[]
    for e in eps:
        m=turn_mask(o_tg)[e]; ts=np.where(m)[0][::step]
        cand=np.where(o_tr[e,:,6]<0.05)[0]
        for t in ts:
            tt=cand[np.argmin(np.abs(o_tr[e,cand,13]-o_tg[e,t,13]))]
            ob=o_tg[e,t]; a0=policy_act(W,ob[None])[0,out_idx]; base.append((a0, policy_act(W,o_tr[e,tt][None])[0,out_idx]))
            r=[]
            for f in fields:
                ob2=ob.copy(); ob2[OBS_FIELDS[f]]=o_tr[e,tt,OBS_FIELDS[f]]; r.append(policy_act(W,ob2[None])[0,out_idx]-a0)
            res.append(r)
    return np.array(base), np.array(res)
for k in [1,0,2]:
    base,res=swap_attrib_all(k)
    order=np.argsort(-np.abs(res.mean(0)))
    print(f"a[{k}]: target {base[:,0].mean():.2f} vs matched train {base[:,1].mean():.2f}; swap effects:", [(fields[j], round(res.mean(0)[j],3)) for j in order[:7]])
```