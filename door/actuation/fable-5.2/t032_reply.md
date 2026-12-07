HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; during handle turning the light joints 2 and 3 carry reaction loads (about 1.5-1.9 and 1.0-1.45 in acceleration units) at or above the target controller's capacity of 1.5 while their unsaturated commands deliver only about 1.0 and 1.3, so joint 2 is pushed back and the elbow stalls, handle progress per unit of posture advance collapses, the policy's posture schedule runs out near 1.09 rad, and the delay adds marginal wrist loops that limit where gain can be restored.

The load calculation gives direct evidence for the force mechanism. In training, joint 2 works against a load of 2.1-2.35 and the elbow against 1.45-1.54, with a capacity of 2.5. In target the capacity is 1.5: joint 2's load (1.4-1.9) exceeds what its mean command delivers (about 1.0), so it is driven backwards at -0.043 rad/s, and in failing episodes the elbow load climbs to 1.45 at handle angle 1.0-1.1, right at the limit, where successes sit at 1.19. The simple loaded-speed relation, speed = (delivered command − load) / 11.8, reproduces the recorded target velocities for joints 0, 2 and 3 (0.068, -0.043, 0.019 predicted against 0.069, -0.043, 0.019 observed), so it is a trustworthy tool for this phase. Joints 0 and 1 see small loads (0.3-0.45) and act as speed sources, and joints 0, 2 and 3 are all commanded below saturation on average (0.72, 0.68, 0.87), which is exactly what the row scaling raises. The offline check I will run before saving is this: holding the recorded loads fixed, the edited commands at the recorded target turn states should give a higher end-effector speed along the handle tangent per unit of joint-1 advance in every target episode, bringing the failing episodes at least up to the current successes; the model must first reproduce the recorded value for the original commands.

```python
def tangent_efficiency(Wd, e, lo=0.3, hi=1.05, delay=2, PL=PL_TG):
    # recorded states of target episode e in the turn; loads from recorded data; commands from Wd at the same states (applied with the delay)
    o = tg['obs'][e]; v = o[:, 35:42]
    a_rec = tg['actions'][e, :, :7]
    a_new = np.clip(policy_forward(Wd, o)[-1][:, :7], -1, 1)
    t_dir = local_tangent(tg, e, 0.3, 1.09); that = t_dir / np.linalg.norm(t_dir); rad = np.linalg.norm(t_dir)
    k = PL['B'] / (1 - PL['A'])
    sp_rec, sp_mod, sp_new, v1_rec, v1_new, rate_obs = [], [], [], [], [], []
    for t in range(delay + 1, 498):
        if lo < o[t, 13] < hi and o[t, 6] < 0.1 and t < 280:
            load = a_rec[t - delay] - (v[t + 1] - PL['A'] * v[t]) / PL['B']       # action units
            r = that @ geo_jac(o[t, 14:21])
            v_mod = k * (a_rec[t - delay] - load); v_new = k * (a_new[t - delay] - load)
            sp_rec.append(r @ v[t]); sp_mod.append(r @ v_mod); sp_new.append(r @ v_new)
            v1_rec.append(v[t, 1]); v1_new.append(v_new[1]); rate_obs.append((o[t + 1, 13] - o[t, 13]) / 0.05)
    f = lambda x: float(np.mean(x))
    return dict(tan_rec=f(sp_rec), tan_model=f(sp_mod), tan_new=f(sp_new), v1_rec=f(v1_rec), v1_new=f(v1_new), handle_rate=f(rate_obs), radius=rad, n=len(sp_rec))

rows = []
for e in succ_tg + fail_tg:
    r0 = tangent_efficiency(W, e); r1 = tangent_efficiency(W_final, e)
    rows.append(dict(ep=e, outcome='S' if tg['success'][e] else 'F', n=r0['n'],
                     tangent_speed_recorded=r0['tan_rec'], model_original=r0['tan_new'], model_edited=r1['tan_new'],
                     handle_rate_x_radius=r0['handle_rate'] * r0['radius'],
                     eff_original=r0['tan_new'] / r0['v1_new'], eff_edited=r1['tan_new'] / r1['v1_new'],
                     gain=(r1['tan_new'] / r1['v1_new']) / (r0['tan_new'] / r0['v1_new'])))
df = pd.DataFrame(rows)
print(df.round(4).to_string(index=False))
print('\nmean by outcome:'); print(df.groupby('outcome')[['tangent_speed_recorded', 'model_original', 'model_edited', 'eff_original', 'eff_edited', 'gain']].mean().round(4))

# same quantity in training rollouts (recorded), for reference: tangent speed per unit q1 speed
def train_eff(e, lo=0.3, hi=1.05):
    o = tr['obs'][e]; m = (o[:, 13] > lo) & (o[:, 13] < hi) & (o[:, 6] < 0.1)
    X = np.c_[o[(o[:, 13] > 0.3) & (o[:, 13] < 1.09) & (o[:, 6] < 0.08), 13], o[(o[:, 13] > 0.3) & (o[:, 13] < 1.09) & (o[:, 6] < 0.08), 6]]
    X = np.c_[X, np.ones(len(X))]; c, *_ = np.linalg.lstsq(X, o[(o[:, 13] > 0.3) & (o[:, 13] < 1.09) & (o[:, 6] < 0.08), 3:6], rcond=None)
    that = c[0] / np.linalg.norm(c[0])
    sp = [that @ geo_jac(o[t, 14:21]) @ o[t, 35:42] for t in np.where(m)[0]]
    return np.mean(sp), np.mean(sp) / o[m, 36].mean()
te = np.array([train_eff(e) for e in succ_tg + fail_tg])
print('training reference (same 18 episodes): tangent speed %.4f m/s, per unit joint-1 speed %.3f m/rad' % (te[:, 0].mean(), te[:, 1].mean()))
```