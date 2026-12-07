HYPOTHESIS: The policy starts the coordinated lift at a fixed delay (~12 steps) after commanding robot0's gripper closed — timed by cues other than robot0's actual finger position (e.g. robot1's fingers / arm progress) — so in the target, where robot0's fingers need ~14 steps to reach the handle, the arm lifts before the fingers have closed on the bar, pulling the gripper off the handle (or catching it marginally); the policy then re-opens and retries.

Seeds 65 and 72 show this plainly: close commanded with d0 = 0.9 cm, fingers still at 0.018-0.024 when the eef starts rising at close+12, fingers then close on nothing (q → 0.001), d0 grows and the policy opens and re-approaches. The training episodes lift at the same step but the fingers were already closed (q ≈ 0.013-0.015) 3-5 steps earlier. The repair should make the lift (and robot0's arm) wait for robot0's actual finger closure or command the close earlier. To choose, I need to know what drives the lift in the network: I will run counterfactual forward passes at lift onset, replacing robot0_gripper_qpos/qvel by "still open" values (and separately robot1's) and measure the change in the arm actions projected onto the lift direction (mean lift-phase action minus pre-lift action from training). If g0q barely affects the lift command but g1q does, the hypothesis is confirmed and the fix is to make the lift read robot0's finger state.

```python
W = {n: load(n) for n in NAMES}
print(NAMES, {n: W[n].shape for n in NAMES})
print('NORM keys', list(NORM.keys()) if hasattr(NORM,'keys') else type(NORM))
# lift direction: mean arm action in steps [lift, lift+15] minus mean in [close0-5, close0] over training episodes
dirs=[]
for e in range(100):
    l=int(T_tr.lift[e]); c=int(T_tr.close0[e])
    if l>0 and c>5:
        dirs.append(tr['actions'][e][l:l+15].mean(0) - tr['actions'][e][c-5:c].mean(0))
lift_dir = np.mean(dirs,0); print('lift_dir', lift_dir.round(2))
# mean action during lift phase itself
la = np.mean([tr['actions'][e][int(T_tr.lift[e]):int(T_tr.lift[e])+15].mean(0) for e in range(100) if T_tr.lift[e]>0],0)
print('mean lift action', la.round(2))
def act(obs):
    return policy_act(W, obs)
# counterfactual at lift onset for training episodes: open g0 fingers
rows=[]
for e in range(100):
    l=int(T_tr.lift[e])
    if l<=0: continue
    o=tr['obs'][e][l].copy()
    base=act(o[None])[0]
    o0=o.copy(); o0[F['robot0_gripper_qpos']]=[0.039,-0.039]; o0[F['robot0_gripper_qvel']]=0
    o1=o.copy(); o1[F['robot1_gripper_qpos']]=[0.039,-0.039]; o1[F['robot1_gripper_qvel']]=0
    a0=act(o0[None])[0]; a1=act(o1[None])[0]
    rows.append([ (a0-base)[:7]@lift_dir[:7], (a0-base)[8:15]@lift_dir[8:15], (a1-base)[:7]@lift_dir[:7], (a1-base)[8:15]@lift_dir[8:15], a0[7]-base[7], a1[15]-base[15], base[:7]@lift_dir[:7], base[8:15]@lift_dir[8:15]])
R=np.array(rows)
print('cols: g0open->r0arm.lift, g0open->r1arm.lift, g1open->r0arm.lift, g1open->r1arm.lift, g0open->a0grip, g1open->a1grip, base r0 lift proj, base r1 lift proj')
print('mean', R.mean(0).round(3)); print('std', R.std(0).round(3))
```