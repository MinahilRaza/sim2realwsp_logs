HYPOTHESIS: The real arm responds about 50 ms later than the training arm around 4 Hz (about 200 ms against 150 ms from action to joint), which is enough to turn the policy's velocity feedback from damping into excitation.

At 4.2 Hz both environments pass a similar fraction of the action target to the joints (about 0.18 on the elbow and wrist), but the target phase corresponds to roughly 200 ms of lag against about 150 ms in training. At that frequency this is 75 degrees of extra lag, a large loss of margin for a loop that already ripples near 5 Hz in training. The surrogate shows the same instability, more strongly than the robot, so it is a pessimistic test bed. I will now test the simplest edit it suggests, scaling the W0 columns of arm_qd and tip_vel, at a few strengths on the target surrogate (target starts, plus the 100 diverse training goals and poses) and on the training surrogate.

```python
def cols_of(kind, frames=range(6), joints=range(7)):
    out=[]
    for h_ in frames:
        o=12+23*h_
        if kind=='q': out += [o+j for j in joints]
        if kind=='qd': out += [o+7+j for j in joints]
        if kind=='tgt': out += list(range(o+14,o+17))
        if kind=='err': out += list(range(o+17,o+20))
        if kind=='tipv': out += list(range(o+20,o+23))
    return out
def edit_vel(alpha_qd, alpha_tv, W=None):
    W = {k:v.copy() for k,v in (W0orig if W is None else W).items()}
    W['W0'][:,cols_of('qd')]*=alpha_qd
    W['W0'][:,cols_of('tipv')]*=alpha_tv
    return W
def ev(W, label, variants=('arx',), verbose=True):
    out={}
    o = sim_tg2(W); s=score_t(o); d,v=tg_metrics(o); out['tg_s']=s; out['tg']=o
    o2 = sim_tg2(W, init=init_tr, idx=np.arange(100)); s2=score_t(o2); d2,v2=tg_metrics(o2); out['div_s']=s2; out['div']=o2
    o3 = simulate_tr(W); s3=score_tr(o3); out['tr_s']=s3; out['trn']=o3
    w=slice(350,400)
    if verbose:
        gid=tg['goal_id']
        print(f"{label:28s} TG20 {s.sum():2d}/20 by goal {[int(s[gid==g].sum()) for g in range(4)]} late d {np.round(d.mean(),3)} v {np.round(v.mean(),3)} | TG-diverse {s2.sum():3d}/100 d {np.median(d2):.3f} v {np.median(v2):.3f} | TRAIN {s3.sum():3d}/100 v {o3['S'][w].mean():.3f}")
    return out
base_ev = ev(W0orig,'original')
for a in [0.75,0.5,0.25,0.0]:
    ev(edit_vel(a,a), f'vel x{a}')
```