HYPOTHESIS: the target cube is heavier (hold-phase action shifts are highly consistent: joint 1 down 0.045, joints 3 and 5 up 0.03 and 0.024, in 14 of 14 episodes), and the policy's reading of noisy dynamic inputs (joint_acc, gripper_qvel) makes its arm and gripper commands chatter, which shakes a heavier cube out of marginal grasps.

The hold-phase action shift is very significant (t-stats 17, 11 and 9), so a heavier cube is the best account of the physics. The sag is only a few mm because the controller is mass-decoupled, so the damage must come from friction-limited grasps rather than from the lift height. Before committing to any fix, I need to know how the policy computes its actions: which input groups drive its output in each phase (approach, close, hold). I'll ablate each observation group (replace it by its mean) and measure the change in each action dimension, separately for the approach, grasp and hold phases of the training rollouts.

```python
W0,b0,W1,b1,W2,b2 = [load(n) for n in ['W0','b0','W1','b1','W2','b2']]
Wd = dict(W0=W0,b0=b0,W1=W1,b1=b1,W2=W2,b2=b2)
# check policy reproduces recorded actions
O_all = tr['obs'].reshape(-1,60)
out = policy_forward(Wd, O_all[:2000])[-1]
print('replay max err vs recorded actions', np.abs(out - tr['actions'].reshape(-1,8)[:2000]).max())
# phases by time (relative to first lift tl): approach t<80, grasp 80..130, hold >=200 (successful eps)
obs_m = O_all.mean(0)
def phase_idx(d, E):
    idx = {'approach':[], 'grasp':[], 'hold':[]}
    for e in range(E):
        idx['approach'] += [(e,t) for t in range(10,80)]
        idx['grasp']    += [(e,t) for t in range(80,130)]
        if d['is_success'][e,200:].mean()>0.95: idx['hold'] += [(e,t) for t in range(200,500)]
    return {k: np.array(v) for k,v in idx.items()}
P = phase_idx(tr,100)
groups = list(OBS_FIELDS.keys())
res = {}
for ph,ix in P.items():
    sel = ix[np.random.RandomState(0).choice(len(ix), min(4000,len(ix)), replace=False)]
    ob = tr['obs'][sel[:,0], sel[:,1]]
    base = policy_forward(Wd, ob)[-1]
    row={}
    for g in groups:
        o2 = ob.copy(); o2[:, OBS_FIELDS[g]] = obs_m[OBS_FIELDS[g]]
        o = policy_forward(Wd, o2)[-1]
        row[g] = np.sqrt(((o-base)**2).mean(0))  # rms change per action dim
    res[ph]=(base.std(0), row)
for ph,(sd,row) in res.items():
    print('=== phase', ph, ' action std per dim', sd.round(2))
    for g in groups:
        print('  ablate %-20s arm-rms %.3f  max-joint %.3f  grip %.3f'%(g, np.sqrt((row[g][:7]**2).mean()), row[g][:7].max(), row[g][7]))
```