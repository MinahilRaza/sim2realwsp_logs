HYPOTHESIS: unknown

Target success is 17/20 (85%), against 18/20 in the matched training episodes and 94% over all 100. The failing episodes differ: 1, 5 and 14 fail in the target, while 9 and 11 fail only in training. The gap is small, so the cause is probably subtle. Next I'll check whether the initial observations match between matched episodes, where the trajectories diverge, and whether the action-to-joint-motion relationship differs (the action gain, for instance).

```python
O_tr, A_tr = tr['obs'], tr['actions']
O_tg, A_tg = tg['obs'], tg['actions']
# initial obs match?
print("t=0 obs max abs diff matched:", np.abs(O_tr[:20,0]-O_tg[:,0]).max())
# first step where obs diverge per episode
for i in range(20):
    d = np.abs(O_tr[i]-O_tg[i]).max(axis=1)
    first = np.argmax(d>1e-6)
    print(i, "first diverge", first, "which fields:", [k for k,s in OBS_FIELDS.items() if np.abs(O_tr[i,first,s]-O_tg[i,first,s]).max()>1e-6][:8])
# action-joint relation: delta joint_pos vs action
jp = OBS_FIELDS['joint_pos']
def gain(O,A):
    dq = O[:,1:,jp]-O[:,:-1,jp]
    a = A[:,:-1,:7]
    num=(dq*a).sum(); den=(a*a).sum()
    return num/den
print("gain train", gain(O_tr,A_tr), "gain target", gain(O_tg,A_tg))
print("gain train first20", gain(O_tr[:20],A_tr[:20]))
# per-joint regression
for j in range(7):
    f=lambda O,A: ((O[:,1:,jp][...,j]-O[:,:-1,jp][...,j])*A[:,:-1,j]).sum()/(A[:,:-1,j]**2).sum()
    print(j, f(O_tr,A_tr), f(O_tg,A_tg))
```