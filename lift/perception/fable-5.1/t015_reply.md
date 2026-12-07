HYPOTHESIS: the target environment corrupts only the cube-position sensor (+1.00 cm constant x-offset, 3 mm white noise); the offset shifts the policy's grasp in −x of its learned set point into the region (true hold offset < −2 cm) where grasps are edge/diagonal and slip, while the noise adds zero-mean jitter with no systematic effect.

The bias is a pure constant offset (slope vs cube position ≈ 0), and the noise produces no mean action change through the network (|mean Δa| < 0.003), so only the offset needs a structural correction; episode 11's late lift and frequent gripper re-opening is state-dependent behaviour that occurs in training too (fraction of negative gripper commands during the hold ranges 0.02–0.35 in both environments). To document the choice, I now compare alternatives numerically on the recorded data: (A) exact de-bias of both cube_x and g2c_x [current edit]; (B) partial de-bias of only one of the two inputs; (C) de-bias plus an extra +0.5 cm set-point shift; (D) halving the gain on the noisiest input g2c_y to reduce jitter. For each I report how far its actions deviate from the reference (original policy on noise-free, bias-free observations), separately for the bias-removal benefit and the cost on clean training behaviour.

```python
def mk(b0shift_idx, amount=0.01, scale_col=None, scale=1.0):
    Wd = {n: load_original(n).copy() for n in NAMES}
    for i in b0shift_idx: Wd['b0'] -= amount*Wd['W0'][:,i]/std[i]
    if scale_col is not None: Wd['W0'][:,scale_col] *= scale
    return Wd
cands = {'A_full_debias': mk([0,7]), 'B_cube_only': mk([0]), 'B_g2c_only': mk([7]), 'C_debias+0.5cm': mk([0,7],0.015), 'D_debias+g2c_y*0.5': mk([0,7],0.01,8,0.5)}
# reference for target obs: original policy on exactly de-biased target obs (noise remains, unavoidable)
ref_tg = act(W, obs_tg - shift)
# clean-training cost: candidate on clean train obs vs original on clean train obs (this is also the training-env behaviour change)
res=[]
for nm, Wd in cands.items():
    dt = act(Wd, obs_tg) - ref_tg
    dc = act(Wd, obs_tr) - act(W, obs_tr)
    res.append((nm, np.sqrt((dt**2).mean()).round(4), np.sqrt((dt[...,7]**2).mean()).round(4), np.sqrt((dc**2).mean()).round(4), np.sqrt((dc[:,0:120]**2).mean()).round(4), np.abs(dc[:,:,7]).mean().round(4)))
print(pd.DataFrame(res, columns=['cand','rms dA vs debiased ref (target obs)','rms dA7 (target)','rms dA on clean train obs','rms dA clean reach+grasp','mean|dA7| clean']).to_string())
# original policy's deviation on target obs from the de-biased reference, for scale
d0 = act(W, obs_tg)-ref_tg; print('original: rms dA vs debiased ref (target obs):', np.sqrt((d0**2).mean()).round(4))
# D: how much noise jitter does it remove? synthetic noise on train obs
rng=np.random.default_rng(0); n=rng.normal(0,0.0029,size=obs_tr.shape[:2]+(3,)); On=obs_tr.copy(); On[...,0:3]+=n; On[...,7:10]+=n
for nm in ['A_full_debias','D_debias+g2c_y*0.5']:
    Wd=cands[nm]; j=act(Wd,On)-act(Wd,obs_tr); print(nm,'noise-induced rms dA per action:', np.sqrt((j**2).mean(axis=(0,1))).round(3))
```