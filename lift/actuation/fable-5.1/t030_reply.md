HYPOTHESIS: the policy's relay-like feedback on velocities/accelerations of the redundant joints 0/2/4/5/6 becomes a slow large limit cycle in the half-gain target plant, contaminating a[7] (early close votes during descent, open votes during hold) and the wrist pose; the slower joint-1/3 descent velocity (0.71×) is additionally read as the pre-grasp slowdown.

The evidence is consistent: the collective velocity/acceleration inputs of the redundant joints drive their saturated commands (removing them cuts a[2] saturation in the training hold from 40% to 1% and a[4]/a[6] saturation in the target hold from 44% to ~10–20%), the remaining position loops are restoring with per-step gains 0.2–0.5, and proper grasps give ~2 cm of margin at the learned hold height. I now build the edit in W0/b0: zero the normalised-input columns for v and acc of joints 0/2/4/5/6 (moving their constant mean term into b0, i.e. the network reads those inputs as "always zero"), and scale the v1/v3 columns by 1.4 (= 1/0.71, with the matching b0 correction) so the target's saturated-command descent looks like the training descent. I verify the edited network reproduces the tested input transformation on all recorded observations, then save it and record the open-loop effect per target episode (height of the first two consecutive close votes, hold-phase open votes).

```python
import shutil
W0=load_original('W0').copy(); b0=load_original('b0').copy()
zero_cols=[31+j for j in (0,2,4,5,6)]+[38+j for j in (0,2,4,5,6)]
scale_cols={32:1.4, 34:1.4}
for c in zero_cols:
    b0 += W0[:,c]*(-mean[c]/std[c])
    W0[:,c]=0.0
for c,s in scale_cols.items():
    b0 += W0[:,c]*((s-1)*mean[c]/std[c])
    W0[:,c]*=s
Wnew={k:load_original(k).copy() for k in NAMES}; Wnew['W0']=W0; Wnew['b0']=b0
# equivalence check vs input-transformed original on all target+train obs
allobs=np.concatenate([tg['obs'].reshape(-1,60), tr['obs'][:30].reshape(-1,60)])
diff=np.abs(policy_act(Wnew,allobs)-policy_act(current_weights(),apply_variant2(allobs,**V['A+A2+accR0']))).max()
print('max |diff| edited-net vs transformed-input original:', diff)
print('max normalised |x| of scaled cols:', np.abs((1.4*allobs[:,[32,34]]-mean[[32,34]])/std[[32,34]]).max())
save_edit('W0',W0); save_edit('b0',b0)
print('edited tensors:', edited())
Wc=current_weights()
print('reload check', np.abs(Wc['W0']-W0).max(), np.abs(Wc['b0']-b0).max())
os.makedirs('/work/best_1',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f), '/work/best_1/')
print(os.listdir('/work/best_1'))
# open-loop effect per target episode
print('target ep: first-2-close-vote g2cz orig -> edit | hold open-vote frac orig -> edit')
for i in range(20):
    O=tg['obs'][i]; aE=policy_act(Wc,O)
    h_o=first_two_pos(tg['actions'][i][:,7],O)[1]; h_e=first_two_pos(aE[:,7],O)[1]
    m=tg['is_success'][i]&(np.arange(500)>200)
    fo=(tg['actions'][i][m,7]<0).mean() if m.sum() else np.nan; fe=(aE[m,7]<0).mean() if m.sum() else np.nan
    print('  %2d  %.3f -> %.3f | %.2f -> %.2f'%(i,h_o,h_e,fo,fe))
```