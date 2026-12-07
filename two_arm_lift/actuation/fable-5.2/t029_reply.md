HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment; the policy keeps the two arms in step by issuing commands at or beyond the clip limit and relying on the damping-limited speed, so a faster robot0 gets ahead of robot1, strikes its handle while its descent command is still saturated, lifts its side faster and oscillates in the hold.

The third version does what was intended on the load-bearing joints: in training hold states the mean executed command of joints 2 and 3 is back at 0.583 and 0.725 (original 0.574 and 0.725; second version 0.536 and 0.671), the pace table is unchanged (1.06, 1.08, 1.16, 0.98), and all other outputs are identical to the second version. The larger deviation from the plain law on joints 2 and 3 (0.02-0.04 rms) is the cost of the two units freed for the joint-1 compression, not an error in the velocity path. One number needs a closer look before saving: at rest the ratio of edited to original command is 0.79 and 0.76 on joints 0 and 5 where 0.856 is intended. That would mean the freed units do not average out in the hold phase, because their mean contribution was folded in using all training states, while the hold has its own mean. A systematic offset in the hold matters more than noise, since the hold is the static, torque-limited part of the task. I will measure the mean (signed) effect of freeing the nine layer-1 and seven layer-0 units on each output, separately for reach, lift and hold states, and compare folding with the all-states mean against folding with the hold-phase mean. If the hold-phase offset is material (more than a few hundredths of a command unit) and the hold-phase fold removes it without creating a large offset in the short dynamic phases, I will rebuild with that fold.

```python
def phase_bias(Wd, label):
    r = raw_out(Wd, O_tr)[0]
    d = r - raw_tr
    out = []
    for nm, m in [('reach 0-25', T_tr < 25), ('lift 40-80', (T_tr >= 40) & (T_tr < 80)), ('hold 150+', T_tr >= 150)]:
        out.append((nm, d[m].mean(0), np.sqrt((d[m] ** 2).mean(0))))
    print(label)
    for nm, mu, rms in out:
        print('  %-11s mean change of raw: robot0 arm %s grip0 %+.3f | robot1 arm %s grip1 %+.3f || rms all outputs %.3f' % (
            nm, np.round(mu[:7], 3), mu[7], np.round(mu[8:15], 3), mu[15], np.sqrt((rms ** 2).mean())))
    return r

# freed units only, no velocity term, no scaling, no compression: all 7 layer-0 units and 9 layer-1 units, mean folded over ALL training states
U1all = np.concatenate([U1b, UC])
def build_freed_only(m0, m1):
    Wn = {n: W_orig[n].copy() for n in W_orig}
    Wn['b1'] = Wn['b1'] + W_orig['W1'][:, U0b] @ m0[U0b]; Wn['W1'][:, U0b] = 0.0
    Wn['b2'] = Wn['b2'] + W_orig['W2'][:, U1all] @ m1[U1all]; Wn['W2'][:, U1all] = 0.0
    return Wn
_ = phase_bias(build_freed_only(h0_tr.mean(0), h1_tr.mean(0)), 'fold with mean over all training states:')
mhold = T_tr >= 150
_ = phase_bias(build_freed_only(h0_tr[mhold].mean(0), h1_tr[mhold].mean(0)), 'fold with mean over hold states (steps 150+):')
mhs = mhold & np.repeat(succ_tr, 500)
_ = phase_bias(build_freed_only(h0_tr[mhs].mean(0), h1_tr[mhs].mean(0)), 'fold with mean over hold states of successful episodes:')
print('mean activity of freed layer-0 units: all states', np.round(h0_tr.mean(0)[U0b], 2), '| hold', np.round(h0_tr[mhold].mean(0)[U0b], 2), '| reach', np.round(h0_tr[T_tr < 25].mean(0)[U0b], 2))
print('mean activity of freed layer-1 units: all states', np.round(h1_tr.mean(0)[U1all], 2), '| hold', np.round(h1_tr[mhold].mean(0)[U1all], 2), '| reach', np.round(h1_tr[T_tr < 25].mean(0)[U1all], 2))
# size of typical hold commands for reference
print('hold-state mean |raw| per robot0 joint:', np.round(np.abs(raw_tr[mhold][:, :7]).mean(0), 2), ' robot1:', np.round(np.abs(raw_tr[mhold][:, 8:15]).mean(0), 2))
```