HYPOTHESIS: The 1.2x larger target pot raises the handle bar by 2.8 cm and moves it 1.4 cm outward. The policy's feedforward early descent reaches bar height too soon. Even when the descent is delayed, its outward motion in the target is slower than in training, so the fingers still reach the bar 4-5 cm inward and land on the bar or rim.

Run 70 showed the radial aim does follow the real handle: shifting the own handle 1.4 cm outward gives +0.004/+0.006 outward command, mostly via gripper_to_handle. The pot-centre pathway even pushes slightly outward, so the inward bias is not an anchoring error. The remaining puzzle is why the modelled target arm progresses radially more slowly. In the model, with the drive, the arm is still at -4 to -5 cm radially at step 22-30, where training is at -2 to -3 cm.

One possibility is that the policy couples its outward reach to the vertical distance it reads in gripper_to_handle z. That reading is 2.8 cm smaller in the target, so a coordinated "reach out while descending" program would think it is further along than it is.

Next I'll print modelled radial and vertical progress over time for training, target, and target with the drive. I'll also test perceiving the training-like vertical distance: gripper_to_handle z lowered by the extra handle height, alone and with the drive. If the g_z perception restores training-like radial progress, the policy's coordinated reach reads that input and it belongs in the fix.

```python
def run_paths(D, eps, tf=lambda o:o, amps=(0,0), T=41):
    pa = policy_act
    def pa2(W_, obs_):
        a = pa(W_, tf(obs_)).copy()
        a[...,0:7] = np.clip(a[...,0:7] + amps[0]*Jz[0]/np.abs(Jz[0]).max(), -1, 1)
        a[...,8:15] = np.clip(a[...,8:15] + amps[1]*Jz[1]/np.abs(Jz[1]).max(), -1, 1)
        return a
    globals()['policy_act'] = pa2
    try:
        P = {0:[],1:[]}
        for ep in eps:
            trj,_ = model_rollout(Wc, D, ep, T=T); d0,d1 = handle_frame_path(trj); P[0].append(d0); P[1].append(d1)
    finally: globals()['policy_act'] = pa
    return {r: np.array(P[r]) for r in (0,1)}
def gz_shift(o, dz=0.028):
    o = o.copy(); o[...,15] -= dz; o[...,18] -= dz; return o
cases = [('TRAIN orig', tr, range(20), lambda o:o, (0,0)),
         ('TARGET orig', tg, range(20), lambda o:o, (0,0)),
         ('TARGET drive', tg, range(20), lambda o:o, (0.42,0.60)),
         ('TARGET gz-perc', tg, range(20), gz_shift, (0,0)),
         ('TARGET gz+drive', tg, range(20), gz_shift, (0.42,0.60))]
for nm,D,eps,tf,amps in cases:
    P = run_paths(D, eps, tf, amps)
    print(f'{nm:16s}' + ' || '.join(f'r{r} rad ' + ' '.join(f'{P[r][:,t,1].mean():+.3f}' for t in (0,10,20,30,40)) + ' z ' + ' '.join(f'{P[r][:,t,2].mean():+.3f}' for t in (0,10,20,30,40)) for r in (0,1)))
```