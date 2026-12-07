HYPOTHESIS: The target differs only in contact-dependent physics (handle or gripper/door friction or stiffness), because matched episodes stay identical until a contact-related step, but this is unconfirmed.

Run 3 showed that matched target and training episodes are bit-identical until a first divergence step (19, 61, 43, 24, 51, 19 for the first six episodes). The action at that step differs at the same moment as the observation. The robot dynamics are therefore the same in free motion, and the change is contact-dependent or phase-dependent. After divergence, the target handle often turns to about 1 rad and then rebounds (episode 0 stops at 1.15, episode 2 drops back to about 0). I'll now look at which fields differ first at the divergence step and what phase the arm is in. I'll check whether the gripper and handle are in contact then and whether the arm is moving.

```python
for e in range(8):
    jd = np.abs(O_tg[e]-O_tr[e]).max(1)
    t0 = int(np.argmax(jd>1e-6))
    dd = O_tg[e,t0]-O_tr[e,t0]
    top = np.argsort(-np.abs(dd))[:6]
    print(f"ep{e} first obs diff(>1e-6) at t={t0}; d={np.linalg.norm(O_tr[e,t0,10:13]):.3f} h={O_tr[e,t0,13]:.3f} hinge={O_tr[e,t0,6]:.3f} grip={O_tr[e,t0,60]:.3f}")
    print('   top diffs:', [(fnames[i], float('%.2e'%dd[i])) for i in top])
    print('   action diff at t0-1:', np.abs(A_tg[e,t0-1]-A_tr[e,t0-1]).max(), ' at t0:', np.abs(A_tg[e,t0]-A_tr[e,t0]).max())
    print('   handle_to_eef xyz at t0 (train):', O_tr[e,t0,10:13], ' a7 at t0-1:', A_tr[e,t0-1,7])
```