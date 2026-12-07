HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; during handle turning the light joints 2 and 3 carry reaction loads at or above the target controller's capacity while their unsaturated commands deliver only two thirds of it, so handle progress per unit of joint-1 advance falls below about 0.175 m/rad (training 0.21), the policy's posture schedule runs out near 1.09 rad, and the handle locks; the delay adds marginal wrist loops that limit where gain can be restored.

The check gives a sharp criterion and a sober estimate. The loaded-speed model reproduces the recorded tangent speed in every episode (for example 0.0152 against 0.0152 m/s), and the efficiency, tangent speed per unit of joint-1 speed, separates outcomes perfectly: training 0.212 m/rad, target successes 0.173-0.211, target failures 0.125-0.174. With the edited commands and recorded loads held fixed, every episode improves (9-30%), and five of the seven failures move to 0.176-0.202, at or above the level of current successes, but episodes 5 and 14, the two most extreme door rotations, only reach 0.144. So the candidate is predicted to recover most but not all failures. Before saving I want to know what limits those two episodes. I will break the tangent speed down by joint (each joint's projection times its speed) for the original and edited commands in episodes 5 and 14, next to the training rollouts from the same initial states, to see which joint's contribution is still missing and whether its command is saturated.

```python
def decompose(D, e, Wd=None, PL=PL_TG, delay=2, lo=0.3, hi=1.05, is_target=True):
    o = D['obs'][e]; v = o[:, 35:42]; a_rec = D['actions'][e, :, :7]
    mfit = (o[:, 13] > 0.3) & (o[:, 13] < 1.09) & (o[:, 6] < 0.08)
    X = np.c_[o[mfit, 13], o[mfit, 6], np.ones(mfit.sum())]; c, *_ = np.linalg.lstsq(X, o[mfit, 3:6], rcond=None)
    that = c[0] / np.linalg.norm(c[0])
    a_new = np.clip(policy_forward(Wd, o)[-1][:, :7], -1, 1) if Wd is not None else a_rec
    k = PL['B'] / (1 - PL['A'])
    contr_rec, contr_new, loads, cmd_rec, cmd_new, rr = [], [], [], [], [], []
    for t in range(delay + 1, 498):
        if lo < o[t, 13] < hi and o[t, 6] < 0.1 and t < 280:
            load = a_rec[t - delay] - (v[t + 1] - PL['A'] * v[t]) / PL['B']
            r = that @ geo_jac(o[t, 14:21])
            contr_rec.append(r * v[t]); contr_new.append(r * k * (a_new[t - delay] - load)); loads.append(load); cmd_rec.append(a_rec[t - delay]); cmd_new.append(a_new[t - delay]); rr.append(r)
    m = lambda x: np.mean(x, 0)
    return m(contr_rec), m(contr_new), m(loads), m(cmd_rec), m(cmd_new), m(rr), that

for e in (5, 14, 12, 6):
    cr, cn, ld, c0, c1, r, that = decompose(tg, e, W_final)
    print(f'TARGET ep {e} ({"S" if tg["success"][e] else "F"}) tangent {that.round(2)}')
    print('   projection r_j (m/rad)        ', r.round(3))
    print('   load (action units; capacity 1)', ld.round(2))
    print('   command original | edited      ', c0.round(2), '|', c1.round(2))
    print('   tangent speed by joint original', (cr * 1000).round(1), 'sum %.1f mm/s' % (cr.sum() * 1000))
    print('   tangent speed by joint edited  ', (cn * 1000).round(1), 'sum %.1f mm/s' % (cn.sum() * 1000))
    cr, cn, ld, c0, c1, r, that = decompose(tr, e, None, PL=PL_TR, delay=0)
    print(f'   TRAIN ep {e}: r_j {r.round(3)}  load (action units) {ld.round(2)}  command {c0.round(2)}')
    print('   tangent speed by joint (train) ', (cr * 1000).round(1), 'sum %.1f mm/s' % (cr.sum() * 1000))
```