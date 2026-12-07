HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor), and the policy's close decision depends hardly at all on the carton's height. It closes at roughly the same absolute hand height (~0.93 m) as in training, which is too near the top of the shorter carton, unless something else delays the close.

At the recorded close step, a[7] is saturated at +1 in both environments regardless of a perceived carton shift of ±4 cm (absolute, relative or both). Five steps earlier the shift changes a[7] by only ~0.1-0.3. So the close trigger is not carton-height-gated, and the hand is still commanded downward at -15 to -18 mm/step when closing starts. To find what does trigger the close, I'll run input-substitution counterfactuals: at each close step, replace one observation field group at a time with its value from 5 steps earlier and see which substitution switches a[7] back off. Whichever field the close is most sensitive to (e.g. eef z, joint configuration, gripper qpos, relative position) is the trigger I need to understand before choosing a fix.

```python
groups = list(O.keys())
def substitution(ob, ec, back=5):
    X1 = np.stack([ob[e,t] for e,t in ec if t>=back]); X0 = np.stack([ob[e,t-back] for e,t in ec if t>=back])
    base_a = policy_act(W, X1)[:,7]
    out={}
    for g in groups:
        Xs = X1.copy(); Xs[:,O[g]] = X0[:,O[g]]
        out[g] = np.round(np.median(policy_act(W,Xs)[:,7]-base_a),3), np.round(np.mean(policy_act(W,Xs)[:,7]<0),2)
    Xs = X0.copy()
    out['ALL'] = np.round(np.median(policy_act(W,Xs)[:,7]-base_a),3), np.round(np.mean(policy_act(W,Xs)[:,7]<0),2)
    return out
s_tr = substitution(otr, ec_tr); s_tg = substitution(otg, ec_tg)
for g in groups+['ALL']:
    print(f'{g:18s} train {s_tr[g]}  target {s_tg[g]}')
```