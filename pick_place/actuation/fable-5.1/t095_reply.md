HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay), so the arm runs at ~0.72× speed; the policy reads joint velocity as a progress/phase cue, so in the target it mis-times the grasp (fingers pre-close too early, toppling or missing the carton) and, to a lesser degree, releases early along the carry arc.

The frozen-hold counterfactual shows the rescale delays the target release by only 1–3 steps (yaw ≈ 77° vs original 75–76°, training median 81°), i.e. it recovers roughly half of the 2 cm +x placement drift: the velocity cue explains the drift (+0.55 by substitution) but the uniform rescale restores only about +0.3 at those states, and the slope of pre7 along the arc (−0.1 to −0.15 per step) is set by position cues I should not touch. Since the physical release is in any case 2 steps (≈0.8 cm) later than the command in the target, the residual drift after the edit is ≲1 cm — minor compared with the approach failures (5 of 9), which the edit addresses directly. Before finalising I will run the remaining robustness checks on all recorded states in both environments: that the edited policy keeps the gripper closed during grasp/lift/carry (P(a7 > 0) by phase, original vs edited), that actions at episode start (zero velocity) are unchanged, and that the joint-command changes in the target are confined to the approach/lift phases; then I will update the notes and confirm the saved edit matches /work/best_1.

```python
print('phase-wise P(a7>0), orig -> edited')
for k,nm in enumerate(names):
    mt = lab_tr==k; mg = lab_tg==k
    print(f'  {nm:14s} TRAIN {(a_tr_o[:,:,7][mt]>0).mean():.3f} -> {(a_tr_e[:,:,7][mt]>0).mean():.3f} (n={mt.sum()}) | TARGET {(a_tg_o[:,:,7][mg]>0).mean():.3f} -> {(a_tg_e[:,:,7][mg]>0).mean():.3f} (n={mg.sum()})')
# strictly-held states (grasp true and not yet place): fraction of steps where edited flips hold->open
held_tg = tg['phases'][:,:,1] & ~tg['phases'][:,:,4]; held_tr = tr['phases'][:,:,1] & ~tr['phases'][:,:,4]
for nm,D,held,Ao,Ae in [('TRAIN',tr,held_tr,a_tr_o,a_tr_e),('TARGET',tg,held_tg,a_tg_o,a_tg_e)]:
    fo = (Ao[:,:,7][held]<0).mean(); fe = (Ae[:,:,7][held]<0).mean(); flip = ((Ao[:,:,7][held]>0)&(Ae[:,:,7][held]<0)).mean()
    print(f'{nm} held states n={held.sum()}: P(open cmd) orig {fo:.3f} edit {fe:.3f}; hold->open flips {flip:.3f}')
# episode-start actions unchanged?
d0 = np.abs(a_tg_e[:,:3]-a_tg_o[:,:3]).max(); d0tr = np.abs(a_tr_e[:,:3]-a_tr_o[:,:3]).max()
print('max |da| in first 3 steps: target %.3f train %.3f'%(d0,d0tr))
# where do target joint-command changes concentrate (by phase, mean |da| and fraction of total change)
tot = np.abs(a_tg_e[:,:,:7]-a_tg_o[:,:,:7]).sum()
for k,nm in enumerate(names):
    mg = lab_tg==k; print(f'  TARGET {nm:14s} share of total joint change {np.abs(a_tg_e[:,:,:7]-a_tg_o[:,:,:7])[mg].sum()/tot:.2f}')
# saved edit identical to best_1?
b1 = np.load('/work/best_1/W0.npy'); print('edited W0 == best_1 W0:', np.array_equal(load('W0'), b1), ' files in best_1:', os.listdir('/work/best_1'))
```