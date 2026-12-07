HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay); approach velocities are ~0.72× training and the translational joints lag/stall while the wrist is still turning, and the velocity-driven gripper-close decision reads this as "arrived" and fires early/high, so the premature half-closed fingers topple or miss the carton.

The per-joint comparison shows the residual early closes are not a magnitude issue: at ep10 t=60 the rescaled velocities of the rotation joints (j2, j6) match the training pool, but the elbow j3 is ~0 (−0.09) where training at that geometry has +1.6 ± 0.4 normalised units (ep15: −0.44 vs +0.85; ep2: −0.93 vs +1.1), i.e. the target arm is not descending at that moment while in training it always is; the approach is also much smoother in the target (velocity sign changes 0.42 vs 0.78 per step, command sign changes 0.61 vs 1.14). I will print the time course of dz, dxy, descent velocity, elbow velocity and the original/edited a7 for target ep10 and ep15 against the matched training episodes to see whether the target arm is hovering (translation stalled) when the close fires and how long the edited pre7 excursion lasts. If the hover is a transient of the delayed low-gain controller and the edited pre7 is only marginally positive, a modest further measure on the elbow-velocity pathway may be justified; otherwise I accept these two cases as partially fixed.

```python
np.set_printoptions(linewidth=200)
def p7_series(Wd, obs): return (policy_forward(Wd, obs)[-2] @ Wd['W2'].T + Wd['b2'])[:,7]
for e in [10,15]:
    for name,D,A in [('TARGET',tg,a_tg_o),('TRAIN',tr,a_tr_o)]:
        o = D['obs'][e]; po = p7_series(Wo,o); pe = p7_series(W,o)
        print(f'\n{name} ep{e}: t | dz | dxy | eef_z vel(m/step*100) | v_j0 v_j1 v_j3 v_j5 | gripq | pre7 orig | pre7 edit | a7 rec')
        rng = range(30,100,3) if name=='TARGET' else range(30,100,3)
        for t in rng:
            vz = (o[t,51]-o[t-1,51])*100
            print(f'{t:3d} | {o[t,51]-o[t,9]:.3f} | {np.linalg.norm(o[t,49:51]-o[t,7:9]):.3f} | {vz:+.2f} | {o[t,35]:+.3f} {o[t,36]:+.3f} {o[t,38]:+.3f} {o[t,40]:+.3f} | {o[t,60]:.3f} | {po[t]:+.2f} | {pe[t]:+.2f} | {A[e,t,7]:+.2f}')
```