The fit separates the two effects.

- **Free-space controller.** In train, j0, j1, j4 and j5 recover kp ≈ 43–46 with critical damping (true value 50, so the free-space fit reads about 13% low). In the target at delay 2, the same joints fit kp ≈ 23–29 with kd ≈ 9.4–14, which is again about critical damping. After the 13% bias correction that is roughly 0.55–0.6 of the training stiffness.
- **Delay.** The R² of the velocity fit peaks at delay 2 (j0 0.995, j5 0.986) against 0.987/0.901 at delay 1 and 0.982/0.847 at delay 3, so a 2-step delay is confirmed.
- **Unidentified joints.** j2, j3 and j6 are poorly identified because their actions are mostly saturated and collinear with the intercept. Train and target agree there, so I will assume the same change applies to all joints.
- **Static force versus free speed.** Static push (kp·0.05·a) falls to about 0.56×, while the steady free-space speed per unit action only falls to about 0.85× (0.049/(1−0.607) = 0.125 against 0.075/(1−0.49) = 0.147 rad/s). The target is therefore much weaker at pushing against the handle than at moving freely.
- **What a matched-motion fix needs.** Equating the train and target velocity recursions gives a′ₜ = (c4/c4′)·aₜ₊₂ + ((c3−c3′)/c4′)·vₜ₊₂. That means a gain of about 1.5, an anticipation of 2 steps, and a velocity correction.

Next I'll check how the trajectories diverge in time (reach, handle turn, posture drift) and whether the target loop chatters, which would indicate delay-induced instability, in matched episodes.

```python
def phase_stats(obs, act, name_):
    E = obs.shape[0]
    d = np.linalg.norm(obs[:,:,10:13], axis=2)      # eef-handle distance
    h = obs[:,:,13]; hinge = obs[:,:,6]
    first = lambda m: np.array([np.argmax(m[e]) if m[e].any() else -1 for e in range(E)])
    print(name_, ' t(d<0.03) med', np.median(first(d<0.03)), ' t(h>0.3) ', np.round(np.median(first(h>0.3)),0), ' t(h>1.0) ', np.median(first(h>1.0)), ' t(hinge>0.3)', np.median(first(hinge>0.3)))
    # chatter: mean |a_t - a_{t-1}| per joint in windows
    for (a0,a1) in [(0,60),(60,150),(150,250)]:
        dd = np.abs(np.diff(act[:,a0:a1,:7],axis=1)).mean((0,1))
        print(f'   chatter |da| t{a0}-{a1}:', np.round(dd,3), ' mean|a|', np.round(np.abs(act[:,a0:a1,:7]).mean((0,1)),2))
    return d
d_tr = phase_stats(tr['obs'][:20], tr['actions'][:20], 'train(0-19)')
d_tg = phase_stats(tg['obs'], tg['actions'], 'target     ')
print()
# time-series for matched episode 2 (target fail) and 0 (target success), every 10 steps
for e in [0, 2]:
    print('=== episode', e, 'target success', bool(tg['success'][e]))
    for t in range(0, 260, 20):
        ot, otr = tg['obs'][e,t], tr['obs'][e,t]
        print(f't={t:3d} | TGT d={np.linalg.norm(ot[10:13]):.3f} h={ot[13]:.2f} q0-2,5={np.round(ot[[14,15,16,19]],2)} a0-3={np.round(tg["actions"][e,t,:4],2)}'
              f' | TRN d={np.linalg.norm(otr[10:13]):.3f} h={otr[13]:.2f} q={np.round(otr[[14,15,16,19]],2)} a0-3={np.round(tr["actions"][e,t,:4],2)}')
```