HYPOTHESIS: the target environment corrupts only the cube-position sensor (+1.00 cm x-bias, 3 mm white noise); the bias shifts the policy's grasp 1 cm off its learned set point, producing marginal edge/diagonal grasps that the oscillating arm shakes loose, while the noise adds zero-mean command jitter.

The bias estimate is 0.0100 ± 0.0001 m in x and 0.0000 in y, z (noise std 2.9–3.0 mm per axis), and the first-layer bias shift reproduces the original policy on de-biased observations to 1e-15, so it is an exact re-reading of the sensor rather than a behavioural override. On the matched initial states the edited policy's actions move toward the training actions on exactly the channels the bias affected (joint 3: 0.033→0.006, joint 6: 0.037→0.018, gripper: 0.042→0.029), and the hold-phase gripper command mean returns from 0.488 to 0.541, the training value. I will save this as candidate 1, write the notes, and then examine (a) the nine training failures to know the baseline failure modes and (b) which of the six noisy inputs carries most of the noise sensitivity, to decide whether a second, noise-related edit is justified.

```python
save_edit('b0', b0_new)
print(edited())
import shutil
shutil.rmtree('/work/best_1', ignore_errors=True); shutil.copytree('/work/edited', '/work/best_1')
notes = """# Notes (Lift policy repair)
## Diagnosis
- Target env differs ONLY in the cube-position sensor: observed cube_pos (and gripper_to_cube_pos = cube_pos - eef_pos, exactly) = true + [0.0100, 0, 0] m bias + iid white noise std 2.9-3.0 mm per axis (lag-1 autocorr ~0). eef_pos, cube_quat, joints identical. Reward (computed by env from TRUE distance) matches observed distance 100% in train, 15% in target, ~33% after de-biasing (rest = noise). => physics unchanged.
- Target success 16/20 vs train 91/100. Failures 0,10,11: cube lifted then slips out (fingers close to fully-closed in 3 steps; gripper command not opened). Ep 8 fails in both envs.
- Mechanism: policy's learned hold set point has cube ~0.8 cm in -x of grip site (observed). With bias, true offset ~ -1.8 cm avg, -2.9 cm in eps 0,10 (finger qpos 0.0088 = 6.2 cm gap => cube pinched across diagonal). Arm commands oscillate +-1 step-to-step even in training (limit cycle), so marginal grasps get shaken loose.
- Counterfactual on clean train obs: +1 cm on cube_x/g2c_x shifts mean a3 +0.08, a6 +0.07, a7 -0.05..-0.09 (persistent -> closed loop settles 1 cm off). 3 mm noise -> zero-mean jitter mostly on a2 (rms 0.2-0.27).
## Edits
- Candidate 1 (saved, copy in /work/best_1): b0 <- b0 - 0.01*(W0[:,0]/std0 + W0[:,7]/std7). Exact equivalent of subtracting 1 cm from observed cube x (clip inactive, |x|<5). Verified max diff 1e-15 vs original on de-biased obs. Hold a7 mean on target obs 0.488 -> 0.541 (= train 0.542).
"""
open('/work/notes.md','w').write(notes)
# (a) training failures
fails = np.where(~tr['success'])[0]; print('train failures:', fails)
for e in fails:
    S = tr['is_success'][e]; idx = np.where(S)[0]
    print(e, 'return', round(float(tr['episode_return'][e]),1), 'lifted steps', len(idx), 'first/last', (idx[0], idx[-1]) if len(idx) else None, 'final cube z', obs_tr[e,-1,2].round(3), 'hold finger', obs_tr[e, idx[0]+10:idx[0]+40, 56].mean().round(4) if len(idx)>40 else None, 'min dist', np.linalg.norm(obs_tr[e,:,7:10],axis=1).min().round(3))
# (b) which noisy input drives sensitivity: perturb each separately by +3mm
A_clean_all = act(W, obs_tr[:20])
for i, nm in [(0,'cube_x'),(1,'cube_y'),(2,'cube_z'),(7,'g2c_x'),(8,'g2c_y'),(9,'g2c_z')]:
    sh = np.zeros(60); sh[i]=0.003
    dA = act(W, obs_tr[:20]+sh) - A_clean_all
    print(nm, 'rms dA per action (all steps):', np.sqrt((dA**2).mean(axis=(0,1))).round(3))
```