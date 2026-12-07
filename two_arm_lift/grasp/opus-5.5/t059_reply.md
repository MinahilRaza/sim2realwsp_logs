HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 57 separates the two fixes clearly.
- **F1g is narrow.** It changes only robot0's gripper sign, and only in the approach and closing phases: 22-25% sign flips in the approach and 0 in the hold phase, with no change to any arm action.
- **F2 is broad.** It perturbs both arms in every phase: 0.05 mean change in the approach, 0.11-0.17 in the closing window, and about 0.01 in the hold phase. In the target it brakes only robot0 (vertical drive +0.87 → -0.01 mm/step) while robot1 keeps lifting (+0.66), so I reject F2.
- **F1g's cost in training.** With the fast training gripper, F1g would make 72% of contacts early (median 8 steps before the lowest point), so training success may drop. The training score is reported but not required.

A fix that adapts to the gripper's actual speed would be more robust: "both arms wait until robot0's grasp has settled". To judge whether such a fix is feasible, I first need to know what makes the policy lift in the target's finger-moving states, when in training's finger-moving states both arms still drive down. I will compare input groups between the two sets of states and swap each group in turn, in normalised units, to the training-state mean. I then measure how the arms' vertical drive changes.

If a single group (for example robot1's own gripper state, or the arm joint configuration) flips the lift, that identifies the network's lift gate.

```python
v_tr=obs_tr[...,67]-obs_tr[...,68]; v_tg=obs_tg[...,67]-obs_tg[...,68]
mv_tr=cw_tr&(v_tr<-0.03)&(gap(obs_tr)<0.05); mv_tg=cw_tg&(v_tg<-0.03)&(gap(obs_tg)<0.05)
Otr=obs_tr[mv_tr]; Otg=obs_tg[mv_tg]
Xn_tr=normalize(Otr); Xn_tg=normalize(Otg)
groups=['pot_pos','pot_quat','handle0_xpos','handle1_xpos','gripper0_to_handle0','gripper1_to_handle1',
        'robot0_joint_pos','robot0_joint_vel','robot0_eef_pos','robot0_gripper_qpos','robot0_gripper_qvel',
        'robot1_joint_pos','robot1_joint_vel','robot1_eef_pos','robot1_gripper_qpos','robot1_gripper_qvel']
print('step index of moving states: train med', np.median(np.where(mv_tr)[1]), 'target med', np.median(np.where(mv_tg)[1]))
def fwd_norm(W, Xn):
    h0=np.tanh(Xn@W['W0'].T+W['b0']); h1=np.tanh(h0@W['W1'].T+W['b1']); return h1@W['W2'].T+W['b2']
base_pa=fwd_norm(W_orig,Xn_tg); b_dr=drive(base_pa)
print(f'target moving states orig: r0z {b_dr[0][:,2].mean():+.2f} r1z {b_dr[1][:,2].mean():+.2f}')
rel={}
for gname in groups:
    sl=OBS_FIELDS[gname]; idx=list(range(119))[sl]
    # related cos/sin for joint pos
    if gname.endswith('joint_pos'):
        r=gname.split('_')[0]; idx=idx+list(range(119))[OBS_FIELDS[r+'_joint_pos_cos']]+list(range(119))[OBS_FIELDS[r+'_joint_pos_sin']]
    diff=np.abs(Xn_tg[:,idx].mean(0)-Xn_tr[:,idx].mean(0)).mean()
    X=Xn_tg.copy(); X[:,idx]=Xn_tr[:,idx].mean(0)
    dr=drive(fwd_norm(W_orig,X))
    print(f'{gname:22s} mean|Δnorm| {diff:5.2f} -> swap to train mean: r0z {dr[0][:,2].mean():+.2f} r1z {dr[1][:,2].mean():+.2f}')
```