HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls (pressing harder than it would in training, because its shoulder command also depends on absolute height); at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 68 answers the question about B. B matches the exact inverse-kinematics re-reading closely (shoulder and gripper differences mostly 0.1 to 0.3 rms, medians at most 0.16), and the exact re-reading produces the same shift, for example robot1 un-grasped near the handle: shoulders -0.17 / -0.13 originally, -1.12 / -1.09 exact, -1.07 / -1.15 with B. So the shift is the original network's genuine response when the same relative situation sits 2.8 cm lower in absolute terms. This adds to the diagnosis: because the target handles are higher, the original policy presses down more near the handle than it would in training (stalled on the rim: +0.46 against -0.13 for the training-equivalent state), which helps explain why stalls that self-correct in training (80 to 89%) persist in the target. B removes that. What I still cannot judge is the behaviour after an unclean touchdown under the edit. I will now build a crude contact-aware predictor: a fingertip may not go below bar-top height while a pad is over solid material (the arm does not move in that step), and an arm counts as "entered" once its fingertip is 1 cm below the bar top with pads clear. I calibrate it on the original policy against the recorded grasp outcomes in both environments. If it roughly reproduces the recorded rates (target seeds: robot0 grasps in 11 of 20, robot1 in 15 of 20; training about 95%), I can use it to compare edit variants beyond the first touchdown; if not, I fall back to the first-touchdown yardstick.

```python
def contact_rollout(act_fn, obs0, n_steps, b, enter_depth=0.010, margin=0.0):
    """crude contact model: fingertip cannot go below bar-top height while a pad is over solid (that arm does not move in that step);
    'entered' once fingertip is enter_depth below bar top with pads clear -> arm frozen there."""
    pot19 = obs0[:, :19].copy(); st = {}; gs = {}; N = len(obs0)
    entered = {r: np.zeros(N, bool) for r in (0, 1)}; t_enter = {r: np.full(N, -1) for r in (0, 1)}
    n_block = {r: np.zeros(N, int) for r in (0, 1)}; t_first_block = {r: np.full(N, -1) for r in (0, 1)}
    for r in (0, 1):
        g = obs0[:, 65 + 50*r].astype(float).copy(); gv = obs0[:, 67 + 50*r].astype(float).copy()
        gs[r] = (np.zeros(N), g, gv)
        st[r] = (obs0[:, F[f'robot{r}_joint_pos']].astype(float).copy(), obs0[:, F[f'robot{r}_joint_vel']].astype(float).copy(), obs0[:, F[f'robot{r}_joint_acc']].astype(float).copy(),
                 np.stack([g, -g, gv, -gv], 1), obs0[:, F[f'robot{r}_eef_quat']].astype(float).copy())
    O = []
    for t in range(n_steps + 1):
        o = build_obs(pot19, st); a = np.clip(act_fn(o), -1, 1); O.append(o)
        prop = {}; gsn = {}
        for r in (0, 1):
            q, v, ac, g4, qe = st[r]; d = 0.05 * a[:, 8*r:8*r+7]; c = RESP[r]
            s, g, gv = gs[r]; s = np.clip(s + GRIP['speed'] * np.sign(a[:, 8*r+7]), -1, 1); tgt = 0.02 * (1 - s)
            cp, cv = GRIP['coefs'][r][0], GRIP['coefs'][r][1]
            g2 = np.clip(cp[0] * g + cp[1] * gv + cp[2] * tgt + cp[3], 0.0, 0.0405); gv2 = cv[0] * g + cv[1] * gv + cv[2] * tgt + cv[3]
            gsn[r] = (s, g2, gv2)
            prop[r] = (q + c[:, 0] * d + c[:, 1] * v, c[:, 2] * v + c[:, 3] * d, c[:, 4] * v + c[:, 5] * d, np.stack([g2, -g2, gv2, -gv2], 1), qe)
        o_prop = build_obs(pot19, {r: prop[r] for r in (0, 1)})
        for r in (0, 1):
            loc, _ = tips_local(o_prop, r, tip=TIP); low = loc[..., 2].min(-1); sdv = solid_sd(loc[..., 0], loc[..., 1], b).min(-1)
            blocked = (~entered[r]) & (low < b) & (sdv < margin)
            newly = (~entered[r]) & (~blocked) & (low < b - enter_depth)
            t_enter[r][newly] = t + 1; entered[r] |= newly
            n_block[r] += blocked; t_first_block[r][blocked & (t_first_block[r] < 0)] = t + 1
            q, v, ac, g4, qe = st[r]; hold = (blocked | (entered[r] & ~newly))[:, None]
            st[r] = (np.where(hold, q, prop[r][0]), np.where(hold, 0.0, prop[r][1]), np.where(hold, 0.0, prop[r][2]), prop[r][3], prop[r][4]); gs[r] = gsn[r]
    return dict(O=np.stack(O, 1), t_enter=t_enter, n_block=n_block, t_first_block=t_first_block)
def contact_eval(name, Wx, n_steps=300, show=True, margin=0.0):
    fnx = lambda o: policy_act(Wx, o.astype(np.float32)); res = {}
    for env, o_init, b in (('TARGET', init_T, 0.084), ('TRAIN', init_R, 0.07)):
        C = contact_rollout(fnx, o_init, n_steps, b, margin=margin); res[env] = C
        e0 = C['t_enter'][0] >= 0; e1 = C['t_enter'][1] >= 0
        if show: print(f'  {name:24s} {env:6s} entered r0 {e0.mean():.2f} r1 {e1.mean():.2f} both {(e0 & e1).mean():.2f} | never blocked r0 {(C["n_block"][0] == 0).mean():.2f} r1 {(C["n_block"][1] == 0).mean():.2f} | t_enter med {np.median(C["t_enter"][0][e0]) if e0.any() else np.nan:.0f}/{np.median(C["t_enter"][1][e1]) if e1.any() else np.nan:.0f} p90 {np.percentile(C["t_enter"][0][e0], 90) if e0.any() else np.nan:.0f}/{np.percentile(C["t_enter"][1][e1], 90) if e1.any() else np.nan:.0f}')
    return res
CR = {}
CR['orig'] = contact_eval('original', W_orig)
# calibration against recorded outcomes
sds = tg['seed'].astype(int)
for r in (0, 1):
    rec_g = pf_tg[:, 2 + r] >= 0; pred = CR['orig']['TARGET']['t_enter'][r][sds] >= 0
    print(f'TARGET robot{r}: recorded grasp ever {rec_g.sum()}/20, predicted entered {pred.sum()}/20, agreement {np.mean(rec_g == pred):.2f}; confusion (rec yes & pred yes {np.sum(rec_g & pred)}, rec yes & pred no {np.sum(rec_g & ~pred)}, rec no & pred yes {np.sum(~rec_g & pred)}, rec no & pred no {np.sum(~rec_g & ~pred)}); recorded first grasp t med {np.median(pf_tg[rec_g, 2 + r]):.0f}, predicted entry t med (same seeds) {np.median(CR["orig"]["TARGET"]["t_enter"][r][sds][pred]):.0f}')
    rec_g = tr['phase_first_step'][:, 2 + r] >= 0; pred = CR['orig']['TRAIN']['t_enter'][r] >= 0
    print(f'TRAIN  robot{r}: recorded grasp ever {rec_g.mean():.2f}, predicted entered {pred.mean():.2f}, agreement {np.mean(rec_g == pred):.2f}; recorded first grasp t med {np.median(tr["phase_first_step"][rec_g, 2 + r]):.0f}, predicted entry t med {np.median(CR["orig"]["TRAIN"]["t_enter"][r][pred]):.0f}')
```