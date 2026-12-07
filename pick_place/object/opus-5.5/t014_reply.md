HYPOTHESIS: The target carton is about 3.7 cm shorter, with its top near 0.925 m. The policy's descent depth and close trigger are set mainly by the arm configuration (joint inputs) and a nearly cancelling mix of carton-height inputs, so it does not lower its grasp for the lower carton and closes too high.

Moving the carton down 1.84 cm in the observation, both fields consistently, barely changes the commanded vertical motion (−0.03 mm/step against a −15.6 mm/step base). The relative field alone adds descent (−0.58 mm/step), but the absolute milk z field cancels it (+0.54). The carton-lower perturbation mainly delays closing (grip −0.08). Shifting eef_pos z alone changes nothing, so the network reads hand height mainly from the joint inputs, not eef_pos. Next I'll check the normalisation scales of these inputs and look in detail at a training approach (eef z, commanded and actual vz, grip action, finger opening, contact). I'll also build a consistent virtual hand-height counterfactual: move the joints by inverse kinematics and recompute all derived fields. That will tell me where along the vertical the policy wants to stop and close, as a function of hand height relative to the carton.

```python
mu=NORM['obs_mean']; sd=np.sqrt(NORM['obs_var']+NORM['epsilon']); print('clip',NORM['clip_obs'])
for k,s in OBS_FIELDS.items():
    print(f'{k:18s} mean {np.round(mu[s],3)} sd {np.round(sd[s],3)}')
# eef_quat_site vs eef_quat
o0=tr['obs'][0,100]; print('eef_quat',o0[52:56],'site',o0[56:60])
# joint_vel vs dq/dt
o=tr['obs'][0]; print('jv/dq ratio', np.median((o[2:,35:42])/((o[2:,14:21]-o[1:-1,14:21])/0.05+1e-9),axis=0))
# detailed approach train seed 0
e=idx_tr[0]; o=tr['obs'][e]; a=tr['actions'][e]
cd=cmd_disp(o,a)
for t in range(60,100,2):
    print(t, 'eefz %.4f'%o[t,51], 'dzrel %.4f'%(o[t,51]-o[t,9]), 'vz_cmd %+.2f'%(1000*cd[t,2]), 'vz %+.2f'%(1000*(o[t+1,51]-o[t,51])), 'grip %+.2f'%a[t,7], 'q %.4f'%(o[t,60]-o[t,61]), 'ph', tr['phases'][e,t].astype(int))
```