HYPOTHESIS: the target's handle-position observation carries a fixed world-frame +1.0 cm x bias plus ~3 mm i.i.d. noise; the bias moves the finger-opening point 1 cm toward the lever tip so the door-side finger hits the tip; subtracting the bias at the network input (b0 shift on channels 3 and 10) restores the training behaviour.

The per-episode training table is now available (t_turn ≈ 71–108 steps, t_open ≈ 163–260 for successes). I will correlate the clearance at finger opening with the turning and opening times and the return, to see whether larger clearances slow the task (a cost that an extra safety margin would incur). If t_turn and return are uncorrelated with clearance across 2.4–3.8 cm, a small margin is free in the target and costs little in the training environment; otherwise I keep the exact compensation only.

```python
tt = d_all.set_index('ep')
st2 = st_tr.set_index('ep').join(tt[['t_turn','t_open']]); st2['ret']=tr['episode_return'][st2.index]
ok = st2[(st2.succ) & (st2.t_turn>0)]
print("n=",len(ok))
for col in ['t_turn','t_open','ret','t_fingers_open']:
    print(f"corr(dx, {col}) = {np.corrcoef(ok.dx, ok[col])[0,1]:.3f}")
# binned view
ok['bin']=pd.cut(ok.dx,[-0.04,-0.033,-0.03,-0.027,-0.02])
print(ok.groupby('bin',observed=True)[['t_turn','t_open','ret']].agg(['mean','count']).round(1))
# action deviation on clean training obs for A (1.0cm) and B (1.3cm) by phase
def phase_dev(shift_cm):
    sh=np.zeros(64); sh[[3,10]]=-shift_cm/100.
    Wx=dict(Wo); Wx['b0']=Wo['b0']+Wo['W0']@(sh/std)
    out={}
    for ph,(lo,hi) in {'approach':(0,45),'slide/turn':(45,180),'pull':(180,500)}.items():
        O_=tr['obs'][:,lo:hi].reshape(-1,64); out[ph]=np.sqrt(((policy_act(Wx,O_)-policy_act(Wo,O_))**2).mean(0)).round(3)
    return out
for s in [1.0,1.3,2.0]:
    print(f"shift {s} cm, RMS action deviation on clean training obs:", phase_dev(s))
```