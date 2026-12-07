HYPOTHESIS: Robot0's joint controller has about half its damping in the target environment on all seven joints; this raises robot0's speed per command by 1.8 and slows the decay of speed, so robot0 hits its handle at about twice the training speed and oscillates afterwards, and it also raises robot0's top speed under saturated commands from 0.159 to 0.29 rad/s, which a velocity term cannot fully undo.

The arrival table answers the tolerance question in favour of a damping edit. In the target, the across-bar offset at vertical arrival does not separate outcomes: successes include offsets of 4-7 cm (seeds 1, 2, 6, 16) and failures occur with offsets near zero (seeds 7, 9, 10, 18). In training, episodes arriving 1.5-4.5 cm short succeed somewhat less often (12 of 17) than the rest (about 0.9), a weak effect on few episodes. Gripper closing follows vertical arrival by 4-6 steps in both environments, so the sequence is driven by the arm's state, not by a clock, and an early arrival is followed through consistently. What does differ in every target episode is the speed at contact. Since saturated commands still run faster after a damping edit, the strength of the velocity term decides how fast robot0 is in the last centimetre: the step-matched value 1.93 is exact inside the clip range, while a larger value makes the command leave saturation earlier and lowers speeds for moderately saturated commands, at the price of a slower response inside the range. I will compare a few physically meaningful strengths with the output scale fixed at 0.856: 1.93 (step-matched), 2.86 (the continuous-time damping loss), 4.0, and 6.24 (the value that cancels velocity carry-over completely), using the one-step mismatch split into unsaturated and saturated steps and the one-joint descent recursion with a cleaner pre-grasp command profile, reporting the speed at handle height. The best strength should keep the unsaturated mismatch small while bringing the speed profile in the last centimetre close to training.

```python
# cleaner pre-grasp command profile for joint 1: training states before grasp0 onset, steps >= 6
pf_g0 = tr['phase_first_step'][:, 2]
pre = np.zeros((100, 500), bool)
for i in range(100):
    e = pf_g0[i] if pf_g0[i] > 0 else 60
    pre[i, 6:min(e, 60)] = True
pre = pre.reshape(-1)
gap_all = O_tr[:, 15] * 100
edges = np.arange(-7.0, 2.01, 0.5)
gg, rw, vv_prof = [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = pre & (gap_all >= lo) & (gap_all < hi)
    if m.sum() >= 15:
        gg.append((lo + hi) / 2); rw.append(np.median(raw_tr[m, 1])); vv_prof.append(np.median(O_tr[m, 41]))
gap_grid = np.array(gg); raw_grid = np.array(rw); v_train_prof = np.array(vv_prof)
print('gap centre (cm):      ', np.round(gap_grid, 2))
print('median raw joint 1:   ', np.round(raw_grid, 2))
print('median train speed j1:', np.round(v_train_prof, 3))

def descend2(a_fn, alpha, beta, gamma, delta, g0=-6.0, v0=0.155, n=60):
    g, v = g0, v0; rec = []
    for k in range(n):
        raw = np.interp(g, gap_grid, raw_grid)
        a = np.clip(a_fn(raw, v), -1, 1)
        rec.append((k, g, v, a))
        g = g - (gamma * v + delta * a) * cm_per_rad
        v = alpha * v + beta * a
    return np.array(rec)

def speed_at(rec, gaps=(-2.0, -1.0, -0.5, 0.0, 0.5)):
    return [float(np.interp(gq, rec[:, 1], rec[:, 2])) if rec[:, 1].max() >= gq else np.nan for gq in gaps]

print('law                         | steps to gap -1.5 | speed (rad/s) at gap -2, -1, -0.5, 0, +0.5 cm | furthest gap | min cmd')
cases = [('training env, original', lambda r, v: r, (al, be, ga, de), 0.155),
         ('target env, original', lambda r, v: r, (al2, be2, ga2, de2), 0.279)]
for c in [1.93, 2.86, 4.0, 6.24]:
    cases.append(('target, 0.856 r - %.2f v' % c, (lambda r, v, c=c: 0.856 * r - c * v), (al2, be2, ga2, de2), 0.279))
cases.append(('target, 1.0 r - 2.86 v', lambda r, v: r - 2.86 * v, (al2, be2, ga2, de2), 0.279))
cases.append(('target, gain 0.556', lambda r, v: 0.556 * r, (al2, be2, ga2, de2), 0.279))
for nm, fn, cf, v0 in cases:
    rec = descend2(fn, *cf, v0=v0)
    k15 = int(np.argmax(rec[:, 1] > -1.5))
    print('%-27s | %3d | %s | %.2f | %.2f' % (nm, k15, np.round(speed_at(rec), 3), rec[:, 1].max(), rec[:, 3].min()))

# one-step mismatch on all recorded states for the same strengths (law level), split by regime
for c in [1.93, 2.86, 4.0, 6.24]:
    sc = score('0.856 r - %.2f v' % c, 0.856 * r_tr - c * v_tr, 0.856 * r_tg - c * v_tg, verbose=False)
    tot_tr = np.sqrt(0.72 * sc['train'][0] ** 2 + 0.28 * sc['train'][1] ** 2)
    print('0.856 r - %.2f v : train states unsat %.4f sat %.4f (overspeed %+.4f) all %.4f | target states unsat %.4f sat %.4f (overspeed %+.4f) | DC speed per unit command %.3f, carry-over %.2f, leaves saturation at cruise when raw < %.2f' % (
        c, sc['train'][0], sc['train'][1], sc['train'][2], tot_tr, sc['target'][0], sc['target'][1], sc['target'][2], be2 * 0.856 / (1 - al2 + be2 * c), al2 - be2 * c, (1 + 0.279 * c) / 0.856))
```