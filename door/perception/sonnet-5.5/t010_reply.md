HYPOTHESIS: The target's handle_pos sensor reads the true position plus a constant world-frame bias of +0.0098 m in x plus 2.8 mm white noise. The bias, not the noise, causes the action errors and the failures.

The bias-only edit works offline. On the reconstructed clean target observations, the error versus the intended action drops from 0.168 (joint 3) and 0.172 (gripper) to 0.051 and 0.054, with the mean error essentially zero. On corrupted training observations in all phases the error matches the noise-only floor exactly (0.037 on joint 3 and the gripper). The bias effect is spread across many layer-0 units: patching 80 units still leaves about 0.044 on joint 3. That is why a correction at the input pathway, in b0, is the natural place for the edit rather than a small circuit. The clean-train regression (0.136 on joint 3) is the expected cost of shifting the handle by 1 cm in the training environment.

I'll save this as best_1 and write notes. Then I'll look for a second, fundamentally different fix for comparison: reading the handle position from the clean door signals instead of the corrupted sensor. To judge whether that is viable I'll check how rigid the handle-to-door offset is across all phases, and which axes the policy is most sensitive to under noise.

```python
import shutil, json
for k in ('W0','b0'):
    pass
save_edit('b0', W_B['b0'])
print('edited:', edited())
os.makedirs('/work/best_1', exist_ok=True)
for fn in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',fn), '/work/best_1/'+fn)
open('/work/notes.md','w').write("""# Notes
- Target differs from train ONLY in handle_pos obs (idx 3-5) and derived handle_to_eef_pos (10-12): constant world-frame bias +0.0098 m in x (y,z ~0) + white noise 2.8 mm/axis. door_pos, door_to_eef, joints, eef, gripper identical at step 0.
- Evidence: step-0 diff only in handle fields; within-ep std 2.8mm (train 0); lag1 autocorr ~0; bias stays (0.010,0,0) as hinge opens to 0.45 (sensor, not physical).
- Orig policy action on target obs vs clean-reconstructed obs: rms err joint3 0.168, gripper 0.172, mean err +0.148/-0.156.
- Edit B (saved, best_1): b0 -= (W0[:,[3:6]]/s)@[0.0098,0,0] + (W0[:,[10:13]]/s)@[0.0098,0,0]. Pre-contact err -> 0.051/0.054, all-phase corrupted train err = noise floor (0.037).
""")
# Rigidity of handle-door offset in train across all phases
v_all = (f(tr['obs'],'handle_pos')-f(tr['obs'],'door_pos')).reshape(-1,3)
hing = f(tr['obs'],'hinge_qpos').reshape(-1); hq = f(tr['obs'],'handle_qpos').reshape(-1)
print('train handle-door over ALL steps: mean', v_all.mean(0).round(4), 'std', v_all.std(0).round(4))
print('  z range', v_all[:,2].min().round(4), v_all[:,2].max().round(4))
for lo,hi in [(0,0.02),(0.02,0.1),(0.1,0.2),(0.2,0.3),(0.3,0.5)]:
    m=(hing>=lo)&(hing<hi); print(f' hinge[{lo},{hi}) n={m.sum()} z mean {v_all[m,2].mean():.4f} std {v_all[m,2].std():.4f}')
for lo,hi in [(-0.2,0.05),(0.05,0.5),(0.5,1.0),(1.0,1.6)]:
    m=(hq>=lo)&(hq<hi)&(hing<0.02); print(f' handle_q[{lo},{hi}) hinge~0 n={m.sum()} z mean {v_all[m,2].mean():.4f} std {v_all[m,2].std():.4f}')
# per-axis sensitivity of policy actions to noise (applied equally to hp and h2e), edit B policy
Osub = tr['obs'][:, ::5].reshape(-1,64)
for ax in range(3):
    o2 = Osub.copy(); n = np.zeros((len(o2),3)); n[:,ax] = rng.normal(0,0.0028,len(o2))
    o2[:,idx_hp]+=n; o2[:,idx_h2e]+=n
    print('axis',ax,'noise -> rms action change (edit B)', rms(policy_act(W_B,o2)-policy_act(W_B,Osub)))
```