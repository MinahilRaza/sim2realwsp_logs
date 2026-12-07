HYPOTHESIS: the policy has an approach heuristic "hand below/near the handle → open the fingers", which in the target's lower-friction contact misfires after the hand slides down the lever: fingers open fully (frac_close ≈ 0–5% vs 50% in successes), the hand slides further below the lever and locks into the stuck attractor; during the pull, low friction also lets the lever slide to finger 1, which the policy ignores because it reads only finger 2.

The data show a binary split after contact: successes keep ~50% close commands and f2 ≈ 0.030; failures (train 11/34/49/56/78/9, target 5/14) issue ≤5% close commands, open fully and sink below the lever. To find which input drives the "open" decision I run counterfactual forward passes on the stuck/opening states: resetting the hand height relative to the handle (dz), the distance components, finger 2's position, or symmetrising the fingers, and record the a7 change; the input whose correction flips a7 to closing identifies the misfiring pathway and a candidate for a targeted edit.

```python
def states(O,eps,t0,t1):
    return np.concatenate([O[e,t0:t1] for e in eps])
S_fail_tr=states(tr['obs'],[11,34,49,56,78],60,140)
S_fail_tg=np.concatenate([tg['obs'][14,55:130],tg['obs'][5,50:130]])
S_succ_tr=states(tr['obs'],[0,1,2,3,4,5,6,7,8,10,12,13],55,110)
def cf_table(S,label):
    base=policy_act(W,S)[:,7]
    out={'orig':base}
    for name,fn in [('dz:=0.006',lambda o:(o.__setitem__((slice(None),12),0.006),o)[1]),
                    ('dz:=0.0',lambda o:(o.__setitem__((slice(None),12),0.0),o)[1]),
                    ('f2:=0.030',lambda o:(o.__setitem__((slice(None),61),-0.030),o)[1]),
                    ('f1,f2:=0.030',lambda o:(o.__setitem__((slice(None),60),0.030),o.__setitem__((slice(None),61),-0.030),o)[1]),
                    ('gvel:=0',lambda o:(o.__setitem__((slice(None),62),0.),o.__setitem__((slice(None),63),0.),o)[1]),
                    ('dx:=0',lambda o:(o.__setitem__((slice(None),10),0.0),o)[1]),
                    ('dy:=-0.01',lambda o:(o.__setitem__((slice(None),11),-0.01),o)[1]),
                    ('jvel:=0',lambda o:(o.__setitem__((slice(None),slice(35,42)),0.),o)[1]),
                    ('jacc:=0',lambda o:(o.__setitem__((slice(None),slice(42,49)),0.),o)[1])]:
        o=S.copy(); o=fn(o); out[name]=policy_act(W,o)[:,7]
    print(label, " | ".join(f"{k}: {v.mean():+.2f} (frac>0 {(v>0).mean():.2f})" for k,v in out.items()))
    print("    inputs: dz %.3f dx %.3f dy %.3f f1 %.3f f2 %.3f d %.3f"%(S[:,12].mean(),S[:,10].mean(),S[:,11].mean(),S[:,60].mean(),-S[:,61].mean(),np.linalg.norm(S[:,10:13],axis=1).mean()))
cf_table(S_fail_tr,"TRAIN stuck")
cf_table(S_fail_tg,"TARGET stuck")
cf_table(S_succ_tr,"TRAIN success early-turn")
```