HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment; the policy keeps the two arms in step by issuing commands at or beyond the clip limit and relying on the damping-limited speed, and its own velocity feedback was tuned for the stronger damping, so in the target robot0 runs ahead of robot1, strikes its handle while its descent command is still saturated, and its velocity loop is close to sustained oscillation.

The option table settles the constants against my last change. The exact pair reproduces the training loop (radius 0.57 median, most negative eigenvalue -0.53 at the 5th percentile) but leaves the pace at 1.23, 1.23, 1.32 and 1.15. A uniform 2.86 shifts every eigenvalue by only -0.095 (5th percentile -0.62, no state above a radius of 1.0) and gives the best pace (1.08, 1.08, 1.17, 1.00). The current third version, with static gain 1.0 and 3.93 on joints 2 and 3, has the worst margins: 2.3% of states above a radius of 0.9, 0.8% above 1.0, and a 5th percentile of -0.81, because a full-strength command multiplies the policy's own strong velocity feedback on joint 3 through the larger target response. So protecting the static torque on those joints costs more loop margin than it is worth, especially since the torque deficit with 0.856 is 7% in the hold, not 14% (mean executed command 0.671 against 0.725 on joint 3, because commands above 1.17 still clip to full), which by the measured reaction of -4 per rad is roughly 1 cm at handle0 and half that at the pot centre, against a margin of 3 cm or more in most episodes. I will go back to one pair for all seven joints, 0.856 and 2.86, keep the phase-balanced units and the joint-1 compression, rebuild, rerun the checks including the eigenvalue margins on the actual network, and save this as the fourth version.

```python
S_VEC = np.full(7, 0.856); C_VEC = np.full(7, 2.86)
W_base4 = build_base(S_VEC, C_VEC, U0=U0_F, U1=U1_F)
W_V4, info4 = add_joint1_compression(W_base4, S_VEC[1], UC_F, path_units=U1_F)
r4_tr = raw_out(W_V4, O_tr)[0]; r4_tg = raw_out(W_V4, O_tg)[0]
print('compression: proxy corr %.3f, calibration %.3f*raw %+.3f, centres %s, width %.3f, amplitude %.3f' % (info4['corr'], info4['slope'], info4['icpt'], np.round(info4['centres'], 3), info4['width'], info4['amp']))

# checks
for dn, r4, rfr, O in [('train', r4_tr, rfr_tr, O_tr), ('target', r4_tg, rfr_tg, O_tg)]:
    law = 0.856 * rfr[:, :7] - 2.86 * O[:, 40:47]; jj = [0, 2, 3, 4, 5, 6]
    stat = r4[:, 1] + 2.86 * O[:, 41]; base = rfr[:, 1]; mo = (base >= 1.15) & (base < 3.5)
    print('%s: joints 0,2-6 vs 0.856*raw - 2.86*v rms %.5f | joint-1 static command for base 1.15-3.5: median %.2f (10-90%% %.2f..%.2f), for base 0.5-0.8: %.2f (intended %.2f)' % (
        dn, np.sqrt(((r4[:, jj] - law[:, jj]) ** 2).mean()), np.median(stat[mo]), *np.percentile(stat[mo], [10, 90]), np.median(stat[(base >= 0.5) & (base < 0.8)]), 0.856 * np.median(base[(base >= 0.5) & (base < 0.8)])))
stat_all = r4_tr[:, :7] + 2.86 * O_tr[:, 40:47]
v_e = np.clip(VCAP * np.abs(stat_all) / (1 + VCAP * 2.86), 0, VCAP); v_t = VTR * np.minimum(np.abs(raw_tr[:, :7]), 1.0)
for nm, m in phases_def:
    print('pace %-15s' % nm, np.round(v_e[m].sum(0) / v_t[m].sum(0), 2), ' all joints %.2f' % (v_e[m].sum() / v_t[m].sum()))
score('no edit', r_tr, r_tg)
score('fourth version (network)', r4_tr[:, :7], r4_tg[:, :7])
for j in [2, 3]:
    print('hold states, joint %d: mean executed command original %.3f | fourth version %.3f' % (j, np.clip(raw_tr[mh_all, j], -1, 1).mean(), np.clip(r4_tr[mh_all, j], -1, 1).mean()))
for dn, r4, a0, Tt in [('train', r4_tr, act_tr, T_tr), ('target', r4_tg, act_tg, T_tg)]:
    de = np.clip(r4, -1, 1) - a0
    print(dn, 'rms change of executed gripper0 / robot1 arm / gripper1 actions:', ' | '.join('%s %.3f / %.3f / %.3f' % (nm, np.sqrt((de[m][:, 7] ** 2).mean()), np.sqrt((de[m][:, 8:15] ** 2).mean()), np.sqrt((de[m][:, 15] ** 2).mean()))
          for nm, m in [('0-25', Tt < 25), ('25-80', (Tt >= 25) & (Tt < 80)), ('150+', Tt >= 150)]))

# eigenvalue margins of the velocity loop with the actual network, training states and target states
sel_t = rng.choice(O_tg.shape[0], 1500, replace=False); Ost = O_tg[sel_t]
for dn, Ox in [('training states', Os), ('target states', Ost)]:
    Jo = vel_jac_net(W_orig, Ox); J4 = vel_jac_net(W_V4, Ox)
    out = []
    for lab, J, a_, b_ in [('train env/original', Jo, al, be), ('target/unedited', Jo, al2, be2), ('target/fourth version', J4, al2, be2)]:
        ev = loop_eigs(J, a_, b_); rho = np.abs(ev).max(1); mn = ev.real.min(1)
        out.append('%s: radius median %.2f 95%% %.2f share>0.9 %.3f share>1 %.3f, most negative 5%% %.2f 1%% %.2f' % (lab, np.median(rho), np.percentile(rho, 95), (rho > 0.9).mean(), (rho > 1).mean(), np.percentile(mn, 5), np.percentile(mn, 1)))
    print(dn, '|', ' || '.join(out))
```