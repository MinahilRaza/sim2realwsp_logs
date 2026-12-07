HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 95 settles the height question. Both variants place the hand 5.1-5.4 mm higher than habitual at the crossing (standard deviation about 1.5 mm, minimum 2 mm, almost no dependence on door yaw). Under the edit the predicted fingertip height at the crossing is above the -17 mm failure threshold in all 100 training start states, including the five that fail in training for arriving too low. So the edit does not push any episode into that failure mode, and if anything it relieves it. Predicted crossing clearance to the short tip is 1.5/2.5/7.0 mm (min/5%/median) for V10, matching training's 1.0/1.8/6.0 mm.

Together with run 94 (the one training failure that did turn the handle had only 1 mm of hook overlap), this says hook depth is the margin to protect, while small shortfalls in clearance are absorbed by the soft joint impedance. I therefore keep the nominal 45 mm and favour V10, which restores hook depth in the turn.

Before saving V10 I want one more independent check at the network level: the along-lever attractor. For states in each phase I displace the hand by a range of offsets along the lever (consistent observations) and find the offset at which the edited policy's command along the lever equals the original policy's command at the undisplaced state. V4 gave about -43 to -47 mm in the approach; in the turn I expect V4 near -38 mm and V10 near -45 mm. If V10's attractor in the turn is not closer to -45 mm than V4's, the kinematic gain does not carry through the network and I stay with V4.

```python
print(inspect.getsource(cart_cmd)[:900]); print('----')
SG = np.array([-0.065, -0.055, -0.045, -0.035, -0.025])
rng = np.random.default_rng(1)

def attractor(Wd, O, l, n_max=220):
    if len(O) > n_max:
        ii = rng.choice(len(O), n_max, replace=False); O = O[ii]; l = l[ii]
    # reference: original policy's commanded joint step at the habitual state, mapped to hand velocity along lever
    def along_cmd(W_, O_):
        a_ = np.clip(raw_out(W_, O_), -1, 1)[:, :7] * 0.05
        J = jac6(O_[:, 14:21])[:, :3, :]                       # positional Jacobian
        v = np.einsum('nij,nj->ni', J, a_)
        return (v * l).sum(1) * 1e3, np.clip(raw_out(W_, O_), -1, 1)[:, 7]
    ref, gref = along_cmd(Worig, O)
    diffs = []; gd = []
    for s in SG:
        Od = cf_obs(O, s * l)
        c_, g_ = along_cmd(Wd, Od)
        diffs.append(c_ - ref); gd.append(np.abs(g_ - gref))
    diffs = np.array(diffs); gd = np.array(gd)                 # [len(SG), n]
    m = diffs.mean(1)
    # zero crossing of the mean command difference (restoring: positive when hand is too far inward)
    sl = np.polyfit(SG * 1e3, m, 1)
    s_star = -sl[1] / sl[0]
    # per-state zero crossing
    sl_i = np.polyfit(SG * 1e3, diffs, 1)
    s_i = -sl_i[1] / sl_i[0]
    ok = sl_i[0] < -0.02
    return s_star, sl[0], np.median(s_i[ok]), np.quantile(s_i[ok], 0.1), np.quantile(s_i[ok], 0.9), ok.mean(), gd[2].mean()

sets = {'approach near (d<0.06,|q|<0.1,h<.05,t<90)': (dB < 0.06) & (np.abs(qB) < 0.1) & (hB < 0.05) & (tB < 90),
        'turn q 0.1-0.5': (qB >= 0.1) & (qB < 0.5) & (hB < 0.05), 'turn q 0.5-0.9': (qB >= 0.5) & (qB < 0.9) & (hB < 0.05), 'turn q 0.9-1.13': (qB >= 0.9) & (qB < 1.13) & (hB < 0.05),
        'pull .05<h<.3': (hB >= 0.05) & (hB < 0.3), 'hold h>.3': hB >= 0.3}
rows = []
for sn, mk in sets.items():
    for nm, Wd in (('V4', W_V4), ('V10', W_V10)):
        s_star, slope, med, p10, p90, okf, gdiff = attractor(Wd, OB[mk], lB[mk])
        rows.append(dict(phase=sn, edit=nm, s_star_mm=s_star, slope_per_mm=slope, per_state_median=med, p10=p10, p90=p90, frac_restoring=okf, grip_diff_at_45=gdiff))
print(pd.DataFrame(rows).round(2).to_string())
```