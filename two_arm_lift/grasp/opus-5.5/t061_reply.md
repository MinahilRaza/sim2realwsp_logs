HYPOTHESIS: In the target environment robot0's gripper opens and closes about 0.53x as fast as in training, while both arms keep the training timing of their lift (robot1's own gripper is normal). Robot0 therefore loses synchrony and is still closing when the lift begins, so the grasp slips or is off-centre.

Run 59 confirms the synchrony restoration on average.
- **On average:** the gap between the moment robot0's fingers are closed and robot1's grasp goes from -4 steps with the training gripper to +4 with the target gripper (an 8-step lag). F1g brings it back to -3 on the training trajectories and -1 on the target trajectories.
- **Per episode, the lead varies a lot.** Seeds 65, 73, 79 and 56 gain only 2-4 steps because their a7 ramp is steep. Seeds 1 and 6 jump 29-40 steps earlier, because there the policy hovers near the handle with a7 around -0.3 for many steps.
- **Why:** a constant offset in the pre-activation gives a time lead inversely proportional to the ramp slope.

Whether the very early closes are harmful depends on where the grip site is when the fingers would meet the bar. I will compare the handle-relative offset at modelled contact (vertical dz = handle z - grip z, and horizontal distance) between the training reference grasps, the recorded target grasps, and F1g's predicted contacts, split into normal-lead and large-lead (more than 10 steps) cases.

If large-lead contacts sit within the dz and horizontal range of reference grasps (the hover position is the grasp position), the variable lead is benign. If they sit well above the bar, I need a slope-independent lead.

```python
def rel_at(o, ts):
    ok=ts>=0; idx=np.where(ok)[0]; r=o[idx,ts[ok],13:16]
    return r[:,2], np.linalg.norm(r[:,:2],axis=1), idx
ref_tc25=first_below(sim_gripper(W_orig,obs_tr,0.211,0.318)[0],0.025,5)
dz,dh,_=rel_at(obs_tr,ref_tc25); print(f'REF train gripper/orig (model contact): dz p10/50/90 {np.percentile(dz,[10,50,90]).round(3)} dh {np.percentile(dh,[10,50,90]).round(3)}')
dz,dh,_=rel_at(obs_tr,g0_tr); print(f'REF train recorded grasp0 onset:      dz p10/50/90 {np.percentile(dz,[10,50,90]).round(3)} dh {np.percentile(dh,[10,50,90]).round(3)}')
g0_tg=first_true(ph_tg,2); m=tg['success'].astype(bool)
dz,dh,idx=rel_at(obs_tg,g0_tg); print(f'TARGET recorded grasp0 onset (all):    dz p10/50/90 {np.percentile(dz,[10,50,90]).round(3)} dh {np.percentile(dh,[10,50,90]).round(3)}')
tcg_tr=first_below(sim_gripper(Wg2,obs_tr,0.111,0.263)[0],0.025,5)
on_g=onset(pre_out(Wg2,obs_tr)[...,7],d0of(obs_tr)); lead=base_tr['onset']-on_g
for nm,sel in [('lead<=10',(lead<=10)&(on_g>=0)),('lead>10',(lead>10)&(on_g>=0))]:
    ts=np.where(sel,tcg_tr,-1); dz,dh,idx=rel_at(obs_tr,ts)
    print(f'F1g tgt gripper, train traj, {nm:8s} n={len(idx):3d}: dz p10/50/90 {np.percentile(dz,[10,50,90]).round(3)} dh {np.percentile(dh,[10,50,90]).round(3)} | train success of these eps {tr["success"][idx].mean():.2f}')
tco_tr=first_below(sim_gripper(W_orig,obs_tr,0.111,0.263)[0],0.025,5); dz,dh,_=rel_at(obs_tr,tco_tr)
print(f'orig tgt gripper, train traj (late case):  dz p10/50/90 {np.percentile(dz,[10,50,90]).round(3)} dh {np.percentile(dh,[10,50,90]).round(3)}')
print('lead distribution (train traj):', np.percentile(lead[on_g>=0],[10,25,50,75,90]), ' frac >10:', np.mean(lead[on_g>=0]>10).round(2))
```