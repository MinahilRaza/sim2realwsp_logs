HYPOTHESIS: The near-goal 4–5 Hz oscillation on the robot is driven by the policy's velocity read-outs. The joint-velocity and fingertip-velocity inputs carry most of the action fluctuation (wr1: 0.086 and 0.072 normalized std). The gripper velocity f1x qd, which rattles on the real robot but is quiet in training, adds a further 0.032. Together these give the policy too much high-frequency loop gain for the robot's `predict(0.2)` / 10 Hz SDK command path.

The decomposition confirms where the target action fluctuations come from. Arm joint velocities and tip_vel dominate every joint's fluctuation, 5–10× their training contribution. f1x qd adds a quarter to a third of the qd share on wr1 (8× training). The position, error and base inputs contribute little. So the edit should act on the velocity read-outs (W0 columns for hist*_arm_qd and hist*_tip_vel), and f1x qd is the input with the least physical relevance (the gripper is not controlled). Next I will try several strengths on actually edited networks:
- κ_v ∈ {1, 0.8, 0.7, 0.6, 0.5} for the arm qd and tip_vel columns;
- f1x-qd columns either kept or set to 0.

For each, I will recompute the loop eigenvalues from the edited network's Jacobians. I will also measure, on the recorded target hold-phase observations, how much the action fluctuation shrinks for the same inputs (an open-loop proxy for loop-gain reduction). I expect the target loop margin to fall below 1 around κ_v ≈ 0.8, and zeroing f1x qd to help mainly wr1.

```python
F1X_QD=GC['f1x_qd']; ARMQD6=GC['arm_qd6']
def make_edit(kv, kf1x, ktv=None):
    ktv = kv if ktv is None else ktv
    Wd={k:v.copy() for k,v in W_orig.items()}
    Wd['W0'][:,ARMQD6]*=kv; Wd['W0'][:,F1X_QD]*=kf1x; Wd['W0'][:,TV_COLS]*=ktv
    return Wd
def hold_action_std(Wd, D, es):
    s=[]
    for e in es:
        L=int(D['length'][e]); d,v=dist_speed(D,e)
        if not (d<0.05).any(): continue
        n0=int(np.argmax(d<0.05))+10; a=np.clip(policy_forward(Wd,D['obs'][e,n0:L])[-1][:,:6],-1,1)
        s.append(np.std(np.diff(a,axis=0),0))   # step-to-step fluctuation
    return np.mean(s,0)
base_tg=hold_action_std(W_orig,tg,range(20)); base_tr=hold_action_std(W_orig,tr,range(1,30))
print('orig step-to-step action std TG', np.round(base_tg,3),' TR', np.round(base_tr,3))
for kv,kf in [(1,1),(1,0),(0.8,1),(0.8,0),(0.7,0),(0.6,0),(0.5,0)]:
    Wd=make_edit(kv,kf)
    Jt=jac_W(Wd,S_tg[idx_tg]); Jr=jac_W(Wd,S_tr[idx_tr])
    Et=loop_eigs(H_from_J(S_tg[idx_tg],Jt,fq,0.0218),G_tg,0.0218); Er=loop_eigs(H_from_J(S_tr[idx_tr],Jr,fq,0.02),G_tr,0.02)
    ht=crossing_summary(Et,1.5,10); hr=crossing_summary(Er,1.5,10); lt_=crossing_summary(Et,0.3,1.5)
    st=hold_action_std(Wd,tg,range(20)); sr=hold_action_std(Wd,tr,range(1,30))
    print(f'kv={kv} kf1x={kf}: loop TG {ht[0]:.2f}@{ht[1]:.1f}Hz (low {lt_[0]:.2f}) TR {hr[0]:.2f}@{hr[1]:.1f}Hz | hold da-std ratio TG', np.round(st/base_tg,2), ' TR', np.round(sr/base_tr,2))
```