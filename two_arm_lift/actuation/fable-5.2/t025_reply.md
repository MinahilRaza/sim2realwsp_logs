HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment; the policy keeps the two arms in step by issuing commands at or beyond the clip limit and relying on the damping-limited speed, and robot0's descent command (joint 1, held near 3.3 during the reach) is the largest case, so a faster robot0 descends at 1.8 times the training speed, gets ahead of robot1 and strikes its handle while its command is still saturated.

The function-level test of the compression works on both data sets. For base commands between 1.15 and 3.5 the compressed joint-1 command has a median of 0.95-1.12 (10-90% range about 0.7-1.37) against the intended 0.98, which with the velocity term gives a steady speed of 0.148-0.174 rad/s (10-90% range 0.11-0.21) where training cruises at 0.155-0.159 and the saved edit would run at 0.279. Below 0.8 the command is essentially unchanged (0.50 against 0.53 at 0.5-0.8), with a slight softening just under the limit (0.75 against 0.83). So joint 1's reach pace would drop from 1.77 to about 1.0-1.1. I will now write this into the network as a second version: free the two layer-1 units with the next-lowest attribution, recompute the proxy after freeing them, set their input weights to the analytic proxy weights and their output weights on row 1 to the ramp amplitude, and leave everything else from the saved edit as it is. The checks before saving: the network's joint-1 command must match the function-level result, other outputs must change only by the cost of two more freed units, joint 1's pace in the reach must come out near 1, and on the recorded target approach states the predicted next speed of joint 1 must fall towards the training value. I restrict the compression to joint 1's positive side because that is the only command that sits far above the limit for a whole phase; the other joints are within 0.8-1.4 of training pace already.

```python
order1 = [u for u in np.argsort(att1) if u not in set(U1b)]
UC = np.array(order1[:2])                                   # two more layer-1 units for the joint-1 compression
We = {n: np.load(os.path.join('/work/best_1', n + '.npy')) for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']}   # start from the saved first version
x_, p0_, h0e_tr, p1_, h1e_tr, out_ = policy_forward(We, O_tr)
x_, p0_, h0e_tg, p1_, h1e_tg, out_ = policy_forward(We, O_tg)
m1_e = h1e_tr.mean(0)

def build_v2(cap=1.15, rtop=3.7, verbose=True):
    Wn = {n: We[n].copy() for n in We}
    # free the two units: fold their mean contribution into b2, cut their output connections
    Wn['b2'] = Wn['b2'] + We['W2'][:, UC] @ m1_e[UC]
    Wn['W2'][:, UC] = 0.0
    excl = np.concatenate([U1b, UC])
    # base joint-1 command of this network (original units) and its analytic proxy from layer 0
    w2row = Wn['W2'][1].copy(); w2row[excl] = 0.0
    base_tr = (h1e_tr @ w2row + Wn['b2'][1]) / S_GAIN; base_tg = (h1e_tg @ w2row + Wn['b2'][1]) / S_GAIN
    pre1 = h0e_tr @ We['W1'].T + We['b1']
    dbar_ = (1 - h1e_tr ** 2).mean(0); pre1m = pre1.mean(0)
    r_vec = ((w2row * dbar_) @ We['W1']) / S_GAIN
    c0 = (Wn['b2'][1] + w2row @ (m1_e - dbar_ * pre1m) + (w2row * dbar_) @ We['b1']) / S_GAIN
    p_tr_ = h0e_tr @ r_vec + c0
    ma = (base_tr >= 1.0) & (base_tr < 1.5); mb = (base_tr >= 3.0) & (base_tr < 3.5)
    ra_, pa_, rb_, pb_ = np.median(base_tr[ma]), np.median(p_tr_[ma]), np.median(base_tr[mb]), np.median(p_tr_[mb])
    sl = (pb_ - pa_) / (rb_ - ra_); ic = pa_ - sl * ra_
    p_lo, p_hi = sl * cap + ic, sl * rtop + ic
    seg = (p_hi - p_lo) / 2.0; ths = [p_lo + 0.5 * seg, p_lo + 1.5 * seg]; wr = seg / 2.4
    A_r = 1.2 * (S_GAIN / sl) * 2 * wr
    for u, th in zip(UC, ths):
        Wn['W1'][u, :] = r_vec / wr
        Wn['b1'][u] = (c0 - th) / wr
        Wn['W2'][1, u] = -0.5 * A_r
        Wn['b2'][1] -= 0.5 * A_r
    if verbose:
        print('units for compression:', UC, '| proxy corr with base command: train %.3f | calibration proxy = %.3f*raw %+.3f | ramp centres %.2f, %.2f width %.3f amplitude %.3f | max |proxy weight| %.3f, weight on velocity units %s' % (
            np.corrcoef(p_tr_, base_tr)[0, 1], sl, ic, ths[0], ths[1], wr, A_r, np.abs(r_vec).max(), np.round(r_vec[U0b], 4)))
    return Wn, base_tr, base_tg

W_V2, base_tr, base_tg = build_v2()
r2_tr = raw_out(W_V2, O_tr)[0]; r2_tg = raw_out(W_V2, O_tg)[0]
r1_tr = raw_out(We, O_tr)[0]; r1_tg = raw_out(We, O_tg)[0]

# check 1: joint-1 static command (network output plus the velocity term added back) by base-command bin
for dn, r2, base, O in [('train', r2_tr, base_tr, O_tr), ('target', r2_tg, base_tg, O_tg)]:
    stat = r2[:, 1] + C_DAMP * O[:, 41]
    print(dn, ': base raw bin | n | static joint-1 command median (10-90%) | intended | steady speed median (10-90%)')
    for lo, hi in [(-3, -1), (-1, 0.5), (0.5, 0.8), (0.8, 1.15), (1.15, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5)]:
        m = (base >= lo) & (base < hi)
        if m.sum() < 6: continue
        vss = np.clip(VCAP * stat[m] / (1 + VCAP * C_DAMP), -VCAP, VCAP)
        print('   [%4.1f,%4.2f) | %5d | %.2f (%.2f..%.2f) | %.2f | %.3f (%.3f..%.3f)' % (lo, hi, m.sum(), np.median(stat[m]), *np.percentile(stat[m], [10, 90]), np.median(S_GAIN * np.minimum(base[m], 1.15)),
              np.median(vss), *np.percentile(vss, [10, 90])))

# check 2: other outputs change only by the cost of two more freed units
for dn, r2, r1, a0 in [('train', r2_tr, r1_tr, act_tr), ('target', r2_tg, r1_tg, act_tg)]:
    oth = [k for k in range(16) if k != 1]
    print('%s: rms change of executed action vs first version, outputs other than joint 1: %.4f | vs original network, all outputs except robot0 arm: %.4f' % (
        dn, np.sqrt(((np.clip(r2[:, oth], -1, 1) - np.clip(r1[:, oth], -1, 1)) ** 2).mean()), np.sqrt(((np.clip(r2[:, 7:], -1, 1) - a0[:, 7:]) ** 2).mean())))

# check 3: pace of joint 1 by phase (steady speed of the edited network's static command vs training)
stat1 = r2_tr[:, 1] + C_DAMP * O_tr[:, 41]
v_e = np.clip(VCAP * np.abs(stat1) / (1 + VCAP * C_DAMP), 0, VCAP); v_t = VTR * np.minimum(np.abs(raw_tr[:, 1]), 1.0)
print('joint 1 pace with compression:', ' | '.join('%s %.2f' % (nm, v_e[m].sum() / v_t[m].sum()) for nm, m in phases_def))

# check 4: one-step mismatch, robot0 arm, and joint 1 alone
score('first version (network)', r1_tr[:, :7], r1_tg[:, :7])
score('second version (network)', r2_tr[:, :7], r2_tg[:, :7])
for nm, rr_tr, rr_tg in [('no edit', raw_tr, raw_tg), ('first version', r1_tr, r1_tg), ('second version', r2_tr, r2_tg)]:
    out = []
    for O, raw0, rr in [(O_tr, raw_tr, rr_tr), (O_tg, raw_tg, rr_tg)]:
        v = O[:, 41]; mmj = (al2 * v + be2 * np.clip(rr[:, 1], -1, 1)) - (al * v + be * np.clip(raw0[:, 1], -1, 1))
        sat = np.abs(raw0[:, 1]) > 1
        out.append('unsat rms %.4f, sat rms %.4f, sat overspeed %+.4f' % (np.sqrt((mmj[~sat] ** 2).mean()), np.sqrt((mmj[sat] ** 2).mean()), (mmj * np.sign(raw0[:, 1]))[sat].mean()))
    print('joint 1 only, %-15s train states: %s | target states: %s' % (nm, out[0], out[1]))

# check 5: recorded target approach states, joint 1
a2 = np.clip(r2_tg[:, 1], -1, 1); a1 = np.clip(r1_tg[:, 1], -1, 1)
print('gap bin | n | v1 | cmd unedited, first, second version (median) | predicted next v1: unedited, first, second')
for lo, hi in [(-7, -4), (-4, -3), (-3, -2), (-2, -1), (-1, 0), (0, 1)]:
    m2 = pre_t & (gap_t_all >= lo) & (gap_t_all < hi)
    v = O_tg[m2, 41]
    print('[%4.1f,%4.1f) | %3d | %.3f | %.2f %.2f %.2f | %.3f %.3f %.3f' % (lo, hi, m2.sum(), np.median(v), np.median(np.clip(raw_tg[m2, 1], -1, 1)), np.median(a1[m2]), np.median(a2[m2]),
          np.median(al2 * v + be2 * np.clip(raw_tg[m2, 1], -1, 1)), np.median(al2 * v + be2 * a1[m2]), np.median(al2 * v + be2 * a2[m2])))
```