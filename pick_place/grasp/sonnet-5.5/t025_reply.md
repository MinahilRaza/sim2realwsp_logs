HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower. At grasp the policy lifts before contact (it has no wait-for-contact mechanism). At release the carton comes free ~10 steps late, and in seeds 4 and 17 the open command itself also came late along the carry path.

Run 24 shows where closing finger motion occurs. In training it occurs before grasp (18% of steps, hand within 8 cm of the carton 59% of the time) and frequently after placing (48%), but then always far from the carton (median 20 cm). So a "fingers closing → don't lift" pathway would mainly act near the carton during grasping. It would still need to be quiet in the after-place phase, where a push could disturb the placed carton.

On the release side, the timeline in target seed 4 differs from training. The carton entered the compartment region around step 201 (x 0.061, y 0.054), but the open command came only at step 226 (x -0.059). Training seed 4 opened at x 0.077, y 0.084, much earlier along the path. I'll test whether the target's gripper state caused the late open: for target seeds 4 and 17 during carry, recompute a7 with the gripper qpos/qvel replaced by typical training holding values. I'll also compare holding gaps between environments. If a7 turns to open ~20 steps earlier with training-like gripper inputs, the late open is a misreading of the gripper state, a separate reading problem.

```python
# typical holding gripper state in train (carry phase)
Ptr=tr['phases']; mh=Ptr[:,:,3]&Ptr[:,:,1]
print('train holding gap median', np.median((tr['obs'][:,:,60]-tr['obs'][:,:,61])[mh]).round(4), 'qpos0 med', np.median(tr['obs'][:,:,60][mh]).round(4), 'qpos1 med', np.median(tr['obs'][:,:,61][mh]).round(4), 'qvel0 med', np.median(tr['obs'][:,:,62][mh]).round(4))
mt=tg['phases'][:,:,3]&tg['phases'][:,:,1]
print('target holding gap median', np.median((obs_t[:,:,60]-obs_t[:,:,61])[mt]).round(4))
for s in [4,17]:
    i=seeds.index(s); print('seed',s,'train holding gap', np.median((tr['obs'][s,:,60]-tr['obs'][s,:,61])[mh[s]]).round(4) if mh[s].any() else None)
    tt=range(195,235,3) if s==4 else range(170,210,3)
    for t in tt:
        o=obs_t[i,t].copy(); a_orig=policy_act(W,o[None])[0,7]
        o2=o.copy(); o2[60]=np.median(tr['obs'][:,:,60][mh]); o2[61]=np.median(tr['obs'][:,:,61][mh]); o2[62:64]=0
        a_sub=policy_act(W,o2[None])[0,7]
        print(f'  t={t} milk xy {o[7]:.3f},{o[8]:.3f} gap {o[60]-o[61]:.3f} qv {o[62]:+.3f} a7 {a_orig:+.2f} -> with train-like grip state {a_sub:+.2f}  carry={int(tg["phases"][i,t,3])}')
```