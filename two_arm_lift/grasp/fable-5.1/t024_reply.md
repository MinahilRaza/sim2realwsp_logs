HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so robot0 stops descending and lifts before the fingers close on the handle; amplifying the perceived robot0 finger velocity by k≈2.5 recalibrates the detector.

The bias-shift alternative ("close earlier") is rejected: +0.3 on b2[7] gains ~5 steps but produces premature closing (>3 cm from the handle) in 45-62% of episodes because the gripper output dithers around zero during the approach; +0.5 is worse (60-83%). The velocity-perception edit has no such side effect (<1% gripper sign flips). One remaining case to check is seed 53, where the policy reversed robot0's gripper command to open at steps 33-39 while the slow fingers were still closing; I test whether the edited policy keeps closing and keeps the arm down at steps 28-36 (before the recorded state is contaminated by the lift). Then I save the edit with k = 2.5, verify the saved tensors reproduce the computed actions, keep a copy in /work/best_1, and update the notes.

```python
s=53; j=list(seeds_tg).index(s); Wk=edit_qvel(2.5)
print('seed 53 target: step q qvel d0 eefz | orig a0grip a1 lift | k=2.5 a0grip a1 lift')
ao=act(W,tg['obs'][j]); ak=act(Wk,tg['obs'][j]); lo=lift_proj(ao); lk=lift_proj(ak); o=tg['obs'][j]
for t in range(22,42):
    print(f"{t:3d} {fld(o,'robot0_gripper_qpos')[t,0]:.4f} {fld(o,'robot0_gripper_qvel')[t,0]:7.4f} {np.linalg.norm(fld(o,'gripper0_to_handle0')[t]):.3f} {fld(o,'robot0_eef_pos')[t,2]:.3f} | {ao[t,7]:5.2f} {ao[t,1]:5.2f} {lo[t,0]:5.2f} | {ak[t,7]:5.2f} {ak[t,1]:5.2f} {lk[t,0]:5.2f}")
# save edit k=2.5
K=2.5
W0n=W['W0'].copy(); b0n=W['b0'].copy()
for jcol in cols:
    b0n += W['W0'][:,jcol]*(K-1)*mu[jcol]/np.sqrt(var[jcol]+eps)
    W0n[:,jcol] = K*W['W0'][:,jcol]
save_edit('W0', W0n); save_edit('b0', b0n)
print('edited:', edited())
Wsaved={n: load(n) for n in NAMES}
print('check saved == computed:', all(np.allclose(Wsaved[n], edit_qvel(K)[n]) for n in NAMES), 'max diff W0 vs orig only in cols', np.where(np.abs(Wsaved['W0']-W['W0']).max(0)>0)[0], 'b0 change max', np.abs(Wsaved['b0']-W['b0']).max())
os.makedirs('/work/best_1',exist_ok=True)
for f_ in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f_), '/work/best_1/')
print(os.listdir('/work/best_1'))
open('/work/notes.md','a').write("""
## Runs 10-23: mechanism + fix
- Field-replacement at lift onset: robot0_gripper_qvel is the main lift trigger (-0.80 of 2.24 lift proj), then joint vels; qpos weak (-0.21).
- Lift output vs robot0 finger qvel (train lift-onset obs): 2.23 @0, 1.17 @-0.07, 0.29 @-0.12 m/s. Target closing qvel ~ -0.030 (train -0.05..-0.07) => read as 'stopped'.
- Premature lift: cumulative robot0 joint1 action from close+6 to contact (neg=lift): target failures 65:-5.1, 11:-3.9, 56:-3.4, 79:-2.3, 72:-2.1 at k=1; >= -0.7 at k=2; all positive at k>=2.5.
- Seed 73: arm stops descending 5 steps early & lifts while fingers at 0.017 -> handle caught 1.1cm low (dz -0.016 vs -0.004), grasp0 flag off, slips at step ~298/140.
- Alternative 'close earlier' via b2[7]+=0.3/0.5: premature closing in 45-83% of episodes -> rejected.
- EDIT SAVED (run 23): W0[:,67:69] *= 2.5 (robot0_gripper_qvel columns) + exact b0 correction for normalisation mean. Copy in /work/best_1.
  Side effects: train mean|da| approach 0.076 (steps 2-9 only, joint2), closing 0.033, hold 0.015; gripper sign flips <0.5%.
""")
```