HYPOTHESIS: The 2-step action delay pushes the arm's lateral and wrist position loops (joint 2 worst, then 4, 6 and 0) past their stability limit, turning the harmless step-to-step chatter of training into a slow limit cycle of 8 to 15 steps; the gripper output reads those joint velocities, so the oscillation closes the gripper too early during descent and produces runs of several consecutive open commands during the hold, which loosen or release the cube.

The gripper's own loop is cleared. Finger motion depends only on the sign of the command (the gap closes by about 0.0023 m per step for any positive value), and freezing the gripper inputs leaves the hold-phase open runs unchanged (longest run 8.75 to 7.9), whereas freezing the joint velocity inputs cuts the fraction of open commands from 0.24 to 0.04 and freezing all arm state cuts it to 0.01. The target hold trace shows a clean 15-step limit cycle on joints 2, 4 and 6 with velocities of plus or minus 0.09 rad/s and commands hitting plus or minus 1, and the gripper command going negative for 3 to 4 steps in each cycle; the training trace shows a 4-step chatter and a gripper command that stays positive. So both failure mechanisms come from the arm oscillation, and restoring stability of the arm loops addresses the cause. I will now decide the joint set and gain factor with the full coupled loop model: several joint sets and factors, at descent and hold states from both environments, under delays of 1, 2 and 3 steps for robustness, and under the training response to predict the effect in the training environment. What I want to see is a choice where no fast-growing slow mode remains at delay 2, that still holds at delay 3, and that sits near the 0.55 from the dead-time argument instead of at an edge.

```python
import numpy as np
D_tg = [ob for ob, K in S_tg]; D_tr = [ob for ob, K in S_tr]

# cache unclipped finite-difference gains and saturation flags of the ORIGINAL policy at all analysis states
def raw_gain(ob):
    h = 0.02 * sig
    Ap = policy_forward(W, ob[None] + np.diag(h))[5]; Am = policy_forward(W, ob[None] - np.diag(h))[5]
    return ((Ap - Am) / (2 * h[:, None])).T, policy_forward(W, ob[None])[5][0]
cache = {}
for nm, states, Gfn in [('descent/train', D_tr, obs_jac_q), ('descent/target', D_tg, obs_jac_q), ('hold/train', H_tr, obs_jac_hold), ('hold/target', H_tg, obs_jac_hold)]:
    cache[nm] = [(raw_gain(ob) + (Gfn(ob),)) for ob in states]

def eval_gain(nm, gvec, P, E, d, slow_only=True):
    # output gain vector gvec[7] applied to arm rows; clip re-evaluated on the scaled pre-activation
    rad, per = [], []
    for K, pre, G in cache[nm]:
        K2 = K.copy()
        for j in range(7):
            K2[j] = 0 if abs(gvec[j] * pre[j]) > 1 else K[j] * gvec[j]
        r, p = closed_loop_G(K2, G, P, E, d); rad.append(r); per.append(p)
    rad, per = np.array(rad), np.array(per)
    un = rad > 1.001
    return un.mean(), np.percentile(rad, 90), rad.max(), (np.median(per[un]) if un.any() else np.nan)

def gv(joints, g):
    v = np.ones(7); v[list(joints)] = g; return v
sets = {'none': [], '{2}': [2], '{2,4,6}': [2, 4, 6], '{0,2,4,6}': [0, 2, 4, 6], '{0,2,4,5,6}': [0, 2, 4, 5, 6], 'all 7': list(range(7))}
print('Coupled loop model, target response (kp25, delay 2).  Entry: fraction unstable / 90th pct radius / max radius')
print('%-13s %-5s | %-20s | %-20s | %-20s | %-20s' % ('joint set', 'g', 'descent/train', 'descent/target', 'hold/train', 'hold/target'))
for sn, js in sets.items():
    for g in ([1.0] if sn == 'none' else [0.7, 0.55, 0.4]):
        row = [eval_gain(nm, gv(js, g), P_tg, E_tg, 2) for nm in cache]
        print('%-13s %-5.2f | ' % (sn, g) + ' | '.join('%.2f / %.3f / %.3f ' % r[:3] for r in row))

print('\nRobustness to the delay (kp25 response), g = 0.55.  Entry: fraction unstable / 90th pct radius / median period of unstable mode')
for sn in ['none', '{2,4,6}', '{0,2,4,6}', '{0,2,4,5,6}', 'all 7']:
    for d in [1, 2, 3, 4]:
        row = [eval_gain(nm, gv(sets[sn], 1.0 if sn == 'none' else 0.55), P_tg, E_tg, d) for nm in cache]
        print('%-13s delay %d | ' % (sn, d) + ' | '.join('%.2f / %.3f / %5.1f' % (r[0], r[1], r[3]) for r in row))

print('\nTraining response (kp50, delay 0).  Entry: fraction unstable / 90th pct radius / median period')
for sn, g in [('none', 1.0), ('{0,2,4,6}', 0.55), ('{0,2,4,5,6}', 0.55), ('all 7', 0.55)]:
    row = [eval_gain(nm, gv(sets[sn], g), P_tr, E_tr, 0) for nm in cache]
    print('%-13s g=%.2f | ' % (sn, g) + ' | '.join('%.2f / %.3f / %5.1f' % (r[0], r[1], r[3]) for r in row))
```