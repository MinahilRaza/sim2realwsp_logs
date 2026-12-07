HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy descends feed-forward along a path timed in absolute robot coordinates, so its open fingers reach the height of the rim and bar tops about 15 steps too early, before horizontal alignment is finished, land on top of the rim or a bar and stay pressed there; the absolute hold height also leaves too little lift clearance.

The gripper assumption holds: integrating the sign of the gripper action with an increment of 0.2 per step explains the recorded finger motion best (residual 0.09-0.18 mm per step against 1.9 mm typical change), clearly better than any other increment. This also tells me that only the sign of the gripper command matters, and that the fingers need about ten steps to travel fully. I will add this finger model to the free-space predictor and repeat the validation: replay the original policy from the recorded initial states and compare predicted with recorded gripper paths, up to about step 25 in training (before contact) and step 14 in the target. If the error now stays within a few millimetres, the predictor is ready to evaluate where the fingers are when they reach bar-top height under candidate edits.

```python
def free_rollout(act_fn, obs0, n_steps, pot19=None):
    """contact-free prediction with finger model; act_fn(obs)->actions [N,16]"""
    pot19 = obs0[:, :19].copy() if pot19 is None else pot19.copy(); st = {}; gs = {}
    for r in (0, 1):
        g = obs0[:, 65 + 50*r].astype(float).copy(); gv = obs0[:, 67 + 50*r].astype(float).copy()
        gs[r] = (np.zeros(len(g)), g, gv)
        st[r] = (obs0[:, F[f'robot{r}_joint_pos']].astype(float).copy(), obs0[:, F[f'robot{r}_joint_vel']].astype(float).copy(), obs0[:, F[f'robot{r}_joint_acc']].astype(float).copy(),
                 np.stack([g, -g, gv, -gv], 1), obs0[:, F[f'robot{r}_eef_quat']].astype(float).copy())
    O, A = [], []
    for t in range(n_steps + 1):
        o = build_obs(pot19, st); a = np.clip(act_fn(o), -1, 1); O.append(o); A.append(a)
        for r in (0, 1):
            q, v, ac, g4, qe = st[r]; d = 0.05 * a[:, 8*r:8*r+7]; c = RESP[r]
            s, g, gv = gs[r]; s = np.clip(s + GRIP['speed'] * np.sign(a[:, 8*r+7]), -1, 1); tgt = 0.02 * (1 - s)
            cp, cv = GRIP['coefs'][r][0], GRIP['coefs'][r][1]
            g2 = np.clip(cp[0] * g + cp[1] * gv + cp[2] * tgt + cp[3], 0.0, 0.0405); gv2 = cv[0] * g + cv[1] * gv + cv[2] * tgt + cv[3]
            gs[r] = (s, g2, gv2)
            st[r] = (q + c[:, 0] * d + c[:, 1] * v, c[:, 2] * v + c[:, 3] * d, c[:, 4] * v + c[:, 5] * d, np.stack([g2, -g2, gv2, -gv2], 1), qe)
    return np.stack(O, 1), np.stack(A, 1)

P_tr, PA_tr = free_rollout(orig_fn, obs_tr[:, 0], 45)
P_tg, PA_tg = free_rollout(orig_fn, obs_tg[:, 0], 45)
for name, P, rec in (('train', P_tr, obs_tr), ('target', P_tg, obs_tg)):
    for r in (0, 1):
        err = np.linalg.norm(P[:, :, F[f'robot{r}_eef_pos']] - rec[:, :46, F[f'robot{r}_eef_pos']], axis=-1) * 1000
        gerr = np.abs(P[:, :, 65 + 50*r] - rec[:, :46, 65 + 50*r]) * 1000
        print(f'{name} robot{r}: eef error mm (median/90%) at t=5,10,15,20,25,30,40:', [f'{np.median(err[:, t]):.1f}/{np.percentile(err[:, t], 90):.1f}' for t in (5, 10, 15, 20, 25, 30, 40)],
              ' finger err mm at t=5,10,20:', [f'{np.median(gerr[:, t]):.2f}' for t in (5, 10, 20)])
# when does contact start in the recordings? first step where pot moved > 1 mm
mv_tr = (np.abs(obs_tr[:, :, :3] - obs_tr[:, :1, :3]).max(-1) > 0.001).argmax(1); mv_tg = (np.abs(obs_tg[:, :, :3] - obs_tg[:, :1, :3]).max(-1) > 0.001).argmax(1)
print('first step pot moved >1mm: train percentiles 10/50/90:', np.percentile(mv_tr, [10, 50, 90]), ' target:', np.percentile(mv_tg[mv_tg > 0], [10, 50, 90]), ' never moved (target):', (mv_tg == 0).sum())
```