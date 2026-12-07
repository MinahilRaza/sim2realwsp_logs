HYPOTHESIS: The target delays each action by 2 control steps (with about 0.7× joint response), so the policy keeps correcting errors its two pending actions are already fixing. It overshoots and rings at 1.5–2.5 Hz in its high-gain directions, which misplaces the fingers and leaks into the gripper decision, giving early, high or off-centre grasps.

Run 66 shows the per-joint anticipation candidate passes the offline checks on both environments. Arm-action direction cosine is 0.985–0.994 in every phase. Hold-phase action signs agree 100% with the original, so the zero crossings (set points) are kept. The factors are consistent across episodes (sd ≤ 0.066), and the gripper output is untouched. In the model it brings the target's low-frequency gripper fluctuation to 2.07 / 3.29 (pre / hold), essentially training's 1.79 / 4.91. In the training plant it mainly removes the high-frequency chatter (power 42 → 14 and 77 → 17). One physical side effect needs checking before saving. Lowering an output's gain means any steady action needed against a load (e.g. the cube's weight or controller imperfections) requires a larger position error, so the held height could sag. I estimate that sag from the hold-phase mean actions, mapped through the policy's position gain and the kinematic Jacobian. A sag of a few millimetres is acceptable against the 1.5–2 cm margin; a centimetre-scale sag would mean the factors must spare the gravity-loaded joints.

```python
for name,D,idx in [('target',tg,[e for e in range(20) if tg['success'][e]]),('train',tr,[e for e in range(100) if tr['success'][e]])]:
    A=np.vstack([D['actions'][e][250:500,:7] for e in idx]); am=A.mean(0)
    # extra pre-activation needed: am/fac - am ; position error change dq solving Kq dq = extra (hold Jacobian, arm block)
    extra=am/fac-am
    dq=np.linalg.lstsq(Khold[0][:7],extra,rcond=None)[0]
    deef=Jhold[0:3]@dq
    print(f"{name}: hold mean arm action {np.round(am,3)} -> predicted joint shift {np.round(dq,4)} rad, eef shift {np.round(100*deef,2)} cm")
```