HYPOTHESIS: The target has a 2-step action delay and a joint controller with about 0.55× the training stiffness (critically damped), so the policy's push is late and weaker, the arm takes a slower path to a drifted posture, and it stalls with the handle at about 1.1 rad.

The coefficient fit settled the controller change. At delay 2 the target joints fit kp ≈ 25–29 with critical damping, against 43–46 in train for the identified joints. The free-space speed per unit action is only about 0.85× the training value, but the static push is about 0.56×. What I still need is where the target trajectory departs from training, and whether the target loop chatters. The comparison covers three things: the time to reach the handle, the time to turn it, and the posture drift in matched episodes. I'll also compare the action-to-action change |Δa| between environments. A reach time that is only slightly longer, with the drift concentrated in the turning phase, would support the force-limited stall. Chatter, or a path that differs from the start, would point to delay-induced instability instead.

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
# time-series for matched episode 2 (target fail) and 0 (target success), every 20 steps
for e in [0, 2]:
    print('=== episode', e, 'target success', bool(tg['success'][e]))
    for t in range(0, 260, 20):
        ot, otr = tg['obs'][e,t], tr['obs'][e,t]
        print(f't={t:3d} | TGT d={np.linalg.norm(ot[10:13]):.3f} h={ot[13]:.2f} q0-2,5={np.round(ot[[14,15,16,19]],2)} a0-3={np.round(tg["actions"][e,t,:4],2)}'
              f' | TRN d={np.linalg.norm(otr[10:13]):.3f} h={otr[13]:.2f} q={np.round(otr[[14,15,16,19]],2)} a0-3={np.round(tr["actions"][e,t,:4],2)}')
```