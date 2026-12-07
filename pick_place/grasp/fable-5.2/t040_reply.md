HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); extra gripper read-out weight on a close vote of approach-progress units and on carry-progress units 2 and 76 restores the training timing of grip and release in the target environment.

Per episode on the real target approaches, α = 0.75 puts 11 of 17 grips within −6 to +4 steps of lift onset (original: 8 of 17, with 9 later than +4), with the hand at most 6.1 cm above the carton centre when the fingers arrive and at least 5.2 mm of margin while the hand is high; higher α only makes far cartons earlier without helping the late ones. The four "early" cases are far cartons whose target lift onset was itself delayed by 10–40 steps, so relative to the training lift time they are on time. The remaining late cases (seed 0 at +9, seed 2 at +6) are narrow cartons at middle distance that need about 18–20 steps of closing, and no α helps them, which means the vote switches on too late there. I want to see whether a sharper "about 16 steps before the grip" signal exists: I will measure, for every hidden unit, when it switches state relative to the training grip step in each training episode, and look for units whose switch time has a suitable median lead, small spread, and agreement across near, middle and far cartons.

```python
# per-unit onset time relative to the training grip step: last crossing of the midpoint between far-approach level and grasp level
mid_lvl = (MK['K0'] + MKg[('K2', 'near')] * 0 + ctx_mean(lambda e: tc_tr[e], lambda e: tc_tr[e] + 6).mean(0)) / 2
dirn = np.sign(ctx_mean(lambda e: tc_tr[e], lambda e: tc_tr[e] + 6).mean(0) - MK['K0'])
swing = np.abs(ctx_mean(lambda e: tc_tr[e], lambda e: tc_tr[e] + 6).mean(0) - MK['K0'])
eps_list = list(REF.keys())
onset = np.full((len(eps_list), 256), np.nan)
for n, e in enumerate(eps_list):
    t_ct = REF[e]['t_ct']
    seg = (H1_tr[e, 10:t_ct + 3] - mid_lvl) * dirn            # >0 means 'arrived' state
    on = seg > 0
    for u in np.where(swing > 0.8)[0]:
        col = on[:, u]
        if col[-1]:
            off_idx = np.where(~col)[0]
            first_on = (off_idx[-1] + 1) if len(off_idx) else 0
            onset[n, u] = (10 + first_on) - t_ct
        else:
            onset[n, u] = 5.0                                   # not on by the grip
gl_arr = np.array([xg_ep[e] for e in eps_list])
rows = []
for u in np.where(swing > 0.8)[0]:
    o_ = onset[:, u]
    rows.append(dict(unit=u, swing=swing[u], med=np.nanmedian(o_), q25=np.nanpercentile(o_, 25), q75=np.nanpercentile(o_, 75), p10=np.nanpercentile(o_, 10), p90=np.nanpercentile(o_, 90),
                     near=np.nanmedian(o_[gl_arr == 'near']), mid=np.nanmedian(o_[gl_arr == 'mid']), far=np.nanmedian(o_[gl_arr == 'far']), in_close_vote=u in set(U_C.tolist()), w7=w7[u]))
ON = pd.DataFrame(rows).sort_values('med')
print('units with a large approach->grasp swing: final switch-on time relative to the training grip step (negative = before); sorted by median')
print(ON.round(2).to_string())
```