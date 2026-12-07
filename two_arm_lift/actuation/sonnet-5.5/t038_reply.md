HYPOTHESIS: Robot0's joint impedance controller is underdamped in the target (kp = 50, ζ ≈ 0.5). The G1 weight edit (velocity-damping relays, 0.85 action scaling, joint-1 overdrive halving and speed governor) restores near-trained reach behaviour for robot0 under those dynamics.

In the reach model with target dynamics, the actual edited weights keep robot0 within 7–20 mm of the trained reference path, against 27–83 mm for the unedited network. Robot1's deviation is 10.5 mm against 39 mm. Peak speed drops from 0.61 to 0.43, and the hand settles at the trained distance from its handle (d0 0.057/0.061/0.073 vs 0.062/0.060/0.069). Repurposing the 15 units costs 4–8 mm of deviation on its own under training dynamics. Under training dynamics the edit over-damps robot0 (deviation up to 28 mm, peak speed 0.29 vs 0.33), but the hand still reaches the handle region (d0 0.052). Some drop in the training environment is expected and acceptable, since that result is only reported. I'll save G1 as the current candidate and keep a copy in /work/best_1. Then I'll check where the edited actions differ from the original on recorded states, per phase and per output (robot0 arm, robot0 gripper, robot1). That confirms the change is concentrated in robot0's arm commands and that the gripper and robot1 outputs change only by the small repurposing cost.

```python
import shutil
for n in NAMES:
    save_edit(n, WG1[n].astype(np.asarray(W0[n]).dtype))
print(edited())
shutil.copytree('/work/edited','/work/best_1',dirs_exist_ok=True)
Wcur={n:np.asarray(load(n)) for n in NAMES}
print('saved == built:', all(np.allclose(Wcur[n],WG1[n],atol=1e-6) for n in NAMES))
for envnm,d in [('train',tr),('target',tg)]:
    print(envnm)
    for ph,(a_,b_) in phases.items():
        o=d['obs'][:,a_:b_].reshape(-1,119).astype(np.float64)
        Ao=np.asarray(policy_act(W0,o)); Ae=np.asarray(policy_act(Wcur,o)); dd=np.abs(Ae-Ao)
        print('  %-11s mean|da| r0 arm %.3f (j1 %.3f) r0 grip %.3f | r1 arm %.3f r1 grip %.3f'%(ph, dd[:,0:7].mean(), dd[:,1].mean(), dd[:,7].mean(), dd[:,8:15].mean(), dd[:,15].mean()))
```