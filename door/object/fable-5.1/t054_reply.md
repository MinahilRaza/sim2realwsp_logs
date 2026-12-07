HYPOTHESIS: The target handle resists turning; its reaction force pushes the soft (kp=50) impedance-controlled eef away from the door (+y drift of ≈1–2 cm over the turn), the policy — trained with a freely yielding lever — never had to counteract this, so the eef slides off the lever (dy −0.03, dz +0.03 in failures vs −0.018/+0.009 in the 4 target episodes that succeeded), the push attenuates and the handle stalls below the latch-release angle.

The success/failure split within the target is decisive: finger opening is the same in target successes and failures (0.022 vs 0.020), so finger closure is not what decides success; what differs is the eef staying on the lever (dy, dz) with a sustained push (1.1 vs 0.45) and joint speed. Training ep11 shows the same failure mode even in training when the eef ends up below the lever. I therefore need to know which observed deviations make the policy attenuate its push and whether the policy's response to a forward offset (dy more negative) is a corrective motion toward the door. I run finer group swaps (dy alone, dz alone, each gripper finger, joint_vel, combos) on target turn states, and compute how the policy's joint action changes when dy is perturbed — using the training data's local relation between joint velocities and eef velocity to interpret the resulting eef motion direction.

```python
fine = {'dy':[11],'dz':[12],'dx':[10],'d2e_y':[8],'d2e_z':[9],'grip0':[60],'grip1':[61],'gripvel':[62,63],'vel':list(range(35,42)),'eefq':list(range(52,60)),'eefpos':[49,50,51],'jpos':list(range(14,35))}
def swap(groupnames, src=Ptg, dst=Ptr):
    X=src.copy()
    for g in groupnames:
        X[:,fine[g]]=dst[:,fine[g]]
    return push(policy_act(W,X)).mean()
print('base target %.2f, train %.2f'%(push(policy_act(W,Ptg)).mean(), push(policy_act(W,Ptr)).mean()))
for g in fine: print(f'{g:8s} -> {swap([g]):.2f}')
for combo in (['grip0','grip1'],['grip0','grip1','gripvel'],['dy','dz','d2e_y','d2e_z'],['grip0','grip1','dy','dz','d2e_y','d2e_z','eefpos'],['grip0','grip1','vel'],['grip0','grip1','dy','dz','d2e_y','d2e_z','eefpos','vel'],['grip0','grip1','dy','dz','d2e_y','d2e_z','eefpos','vel','eefq'],['grip0','grip1','dy','dz','d2e_y','d2e_z','eefpos','vel','eefq','jpos']):
    print(combo, '-> %.2f'%swap(combo))
# local Jacobian eef_vel ~ joint_vel from training turn-phase data (least squares on DATA, not weights)
Jrows=[]
for e in range(100):
    m=np.where(mtr[e])[0]; m=m[m<499]
    jv=Otr[e,m,35:42]; ev=(Otr[e,m+1,49:52]-Otr[e,m,49:52])/0.05
    Jrows.append((jv,ev))
JV=np.concatenate([r[0] for r in Jrows]); EV=np.concatenate([r[1] for r in Jrows])
J,_,_,_=np.linalg.lstsq(JV,EV,rcond=None)   # (7,3): eef_vel = joint_vel @ J
print('fit R2 per axis:', (1-((EV-JV@J)**2).sum(0)/((EV-EV.mean(0))**2).sum(0)).round(2))
print('eef motion direction of the push dir (joint space) via J:', (push_dir@J).round(3))
# policy response to dy perturbation on target turn states
for dd in (-0.01,+0.01):
    X=Ptg.copy(); X[:,11]+=dd; X[:,8]+=dd; X[:,50]-=dd
    da=(policy_act(W,X)-policy_act(W,Ptg))[:,:7].mean(0)
    print(f'dy perturb {dd:+.2f}: mean dA {da.round(2)}  -> eef dir {(da@J).round(3)}')
```