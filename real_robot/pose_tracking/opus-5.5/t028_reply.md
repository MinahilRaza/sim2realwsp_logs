HYPOTHESIS: The policy's velocity-feedback pathways (hist*_arm_qd and hist*_tip_vel inputs) give its near-goal loop too much gain at 4–6 Hz for the robot's command path (`predict(0.2)` → 10 Hz SDK trajectories), so it settles into a 4–5 Hz limit cycle that violates the hold-speed limit. Goal 0 is a separate limit that is the same in both environments: the policy keeps the elbow bent, saturates wr1 and commands a body pitch that is never applied, so it stops ~0.07 m short.

The steady-state picture is reassuring for goals 1–3. In training successes the final-second distance has a median of 0.033 m (95th percentile 0.046 m), so once the oscillation is removed the arm should hold within 0.05 m. Goal 0's final actions are identical in training and target (wr1 at 1.24, past the clip; body pitch 1.6, saturated), so it fails because the body is held fixed, not because of the robot environment. Next I will implement candidate A: scale the W0 columns of all joint-velocity (6 frames × 7 joints, including the gripper) and tip-velocity (6 frames × 3) inputs by κ = 0.6. Since velocities are zero at rest, this leaves the policy's rest equilibrium unchanged. I am evaluating it in memory first, not saving yet. I will check (1) the loop eigenvalues recomputed from the edited network's own Jacobians, and (2) how much its actions change on recorded training and target observations, split into approach and hold phases. Confirmation would be a target loop margin of ≈0.7 or lower, unchanged actions at near-rest states, and modest changes during approach.

```python
W_orig = {k: load_original(k) for k in NAMES}
def cols(field_prefixes):
    c=[]
    for h in range(6):
        for fp in field_prefixes:
            sl=F[f'hist{h}_{fp}']; c+=list(range(sl.start, sl.stop))
    return np.array(c)
QD_COLS=cols(['arm_qd']); TV_COLS=cols(['tip_vel'])
def make_vel_edit(kqd, ktv):
    Wd={k:v.copy() for k,v in W_orig.items()}
    Wd['W0'][:,QD_COLS]*=kqd; Wd['W0'][:,TV_COLS]*=ktv
    return Wd
# f1x qd sensitivity (orig)
f1x_cols=[F[f'hist{h}_arm_qd'].start+6 for h in range(6)]
print('|d a/d f1x_qd| summed over frames (mean over target hold states):', np.round(np.abs(Jm_tg[:6][:,f1x_cols]).sum(1),3))
def jac_W(Wd, S, eps=1e-3):
    base=policy_forward(Wd,S)[-1]; J=np.zeros((S.shape[0],9,240))
    for j in range(240):
        Sp=S.copy(); Sp[:,j]+=eps; J[:,:,j]=(policy_forward(Wd,Sp)[-1]-base)/eps
    return J
WA=make_vel_edit(0.6,0.6)
JA_tg=jac_W(WA,S_tg[idx_tg]); JA_tr=jac_W(WA,S_tr[idx_tr])
HA_tg=H_from_J(S_tg[idx_tg],JA_tg,fq,0.0218); HA_tr=H_from_J(S_tr[idx_tr],JA_tr,fq,0.02)
EA_tg=loop_eigs(HA_tg,G_tg,0.0218); EA_tr=loop_eigs(HA_tr,G_tr,0.02)
print('edit A (0.6): TG', crossing_summary(EA_tg,1.5,10), crossing_summary(EA_tg,0.3,1.5), ' TR', crossing_summary(EA_tr,1.5,10), crossing_summary(EA_tr,0.3,1.5))
def action_diff(Wd, D, es):
    rows=[]
    for e in es:
        L=int(D['length'][e]); o=D['obs'][e,:L]
        a0=np.clip(policy_forward(W_orig,o)[-1],-3,3); a1=np.clip(policy_forward(Wd,o)[-1],-3,3)
        d,v=dist_speed(D,e)
        th0=np.clip(a0[:,:6],-1,1)*half; th1=np.clip(a1[:,:6],-1,1)*half
        dd=np.abs(th1-th0).max(1)
        near=d<0.06; slow=v<0.05
        rows.append([dd[~near].mean() if (~near).any() else np.nan, dd[near].mean() if near.any() else np.nan, dd[near&slow].mean() if (near&slow).any() else np.nan])
    return np.nanmean(np.array(rows),0)
print('mean max-joint |dtheta| (rad): [far, near, near&slow]  TRAIN', np.round(action_diff(WA,tr,range(100)),4), ' TARGET', np.round(action_diff(WA,tg,range(20)),4))
```