HYPOTHESIS: the target arm has a 2-step dead time plus an attenuated, slower response to joint commands; the policy's high-gain closed loop then overshoots and oscillates around the carton (knocking it over in 6 of 20 episodes) and reaches/grasps far later, so success drops from 86% to 55%.

The failure table shows that in the target the carton is toppled (min body-z ≤ 0 in ep 2, 9, 10, 13, 16, 19) and grasps are missed or late (reach median 139 vs 86); the successful target episodes are also ~70–100 steps slower. I now want to see the mechanics of a failed approach: for target vs training episode 2 and 16, print the eef–carton horizontal offset, eef height and the joint actions around the approach, to check for overshoot/oscillation (sign flips of joint actions, eef hovering across the carton) and to see whether the hand hits the carton from the side because it descends too far/too early.

```python
def show(e, env, t0, t1, step=3):
    o = env['obs'][e]; a = env['actions'][e]
    for t in range(t0, t1, step):
        rel = o[t,7:10]-o[t,49:52]
        print(f"t={t:3d} eef={np.round(o[t,49:52],3)} milk-eef={np.round(rel,3)} a={np.round(a[t,:7],1)} g={a[t,7]:+.1f} fing={o[t,60]:.3f}", 'ph', ph_tg[e,t].astype(int) if env is tg else ph_tr[e,t].astype(int))
print('TRAIN ep2'); show(2, tr, 30, 75)
print('TARGET ep2'); show(2, tg, 30, 140, 4)
```