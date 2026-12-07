HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so robot0 lifts before the fingers close on the handle; recalibrating the finger-velocity reading — faithful ×2 on the dual-function units and ×3-4 on the pure detector units — fixes the lift timing with small side effects.

The selective/two-tier edits reproduce the lift suppression of the uniform k≈3 edit (all 15 recorded closings end with net "hold/descend" before contact) with 3-8× smaller early-approach deviation; their cost is more gripper sign flips during hold-phase slip events (12% vs 3%), where the original command is already ambivalent (mean +0.09). As a state-independent check of the recalibration I recompute the lift-trigger curve (lift output vs robot0 finger velocity at the training lift-onset observations) for the candidates: a good edit should leave v = 0 unchanged (≈2.2) and map the target's closing speed (−0.03) to roughly what the original gives at −0.06…−0.09 (≈0.8-1.4). I also look at the gripper-command change distribution at slip events. Then I save the chosen variant (two-tier A3/B2 unless the check favours another) and keep the uniform edit as /work/best_1.

```python
cands={'orig':W,'uniform2.5':edit_qvel(2.5),'sel4':edit_sel(4.0,sel_units),'A3B2':edit_two_tier(3.0,2.0),'A4B2':edit_two_tier(4.0,2.0)}
print('lift proj r0 at train lift-onset obs vs robot0 finger qvel:  v=0, -0.015, -0.03, -0.045, -0.06')
for nm,Wd in cands.items():
    row=[]
    for v in [0.0,-0.015,-0.03,-0.045,-0.06]:
        O2=O_l.copy(); O2[:,F['robot0_gripper_qvel']]=[v,-v]; a=act(Wd,O2); row.append((lift_proj(a)[:,0].mean(), a[:,1].mean()))
    print(f'{nm:11s}', ' '.join(f'{l:5.2f}(j1 {j:5.2f})' for l,j in row))
# slip-event gripper command change distribution
for nm in ['uniform2.5','sel4','A3B2']:
    Wd=cands[nm]; A0=act(W,tr['obs'].reshape(-1,119)).reshape(100,500,16); Ak=act(Wd,tr['obs'].reshape(-1,119)).reshape(100,500,16)
    qv=fld(tr['obs'],'robot0_gripper_qvel')[...,0]; sl=(M_tr==2)&(np.abs(qv)>0.02)
    g0=A0[sl][:,7]; g1=Ak[sl][:,7]
    print(f'{nm}: slip events: frac orig>0.3 & new<-0.3: {((g0>0.3)&(g1<-0.3)).mean():.3f}; frac orig<-0.3 & new>0.3: {((g0<-0.3)&(g1>0.3)).mean():.3f}; corr {np.corrcoef(g0,g1)[0,1]:.3f}; mean|dgrip| {np.abs(g1-g0).mean():.3f}')
```