HYPOTHESIS: The 2-step action delay destabilises the policy's high-gain fast feedback on the lateral and wrist joints (0, 2, 4, 5, 6), most likely its velocity and acceleration damping terms, which were tuned for an undelayed arm; the resulting slow oscillation (period about 11 steps) modulates the gripper command so the fingers close 1 to 2 cm too high and the cube is pinched near its top.

The result overturned my planned fix, and I am glad I tested before saving. The velocity lead makes the predicted loop worse at every horizon: at descent states under the target response the median radius rises from 1.05 at tau 0 to 1.19 at tau 0.1 s, with all states unstable and the period shortening to 7.5 steps, and under the training response it rises from 1.02 to 1.76. So position extrapolation is rejected; the instability is not a lack of lead on a position loop. In contrast, lowering the output gain of joints 0, 2, 4, 5, 6 to 0.7 leaves only 6 percent of target states unstable, and to 0.5 none. A lead that adds velocity gain hurting, while less gain helps, suggests the unstable loop is the velocity (and possibly acceleration) feedback itself, which already chatters at period 2 in training. I need to localise this before choosing between an output-gain edit and an input-pathway edit. In the linear model I will scale the position, velocity and acceleration pathways of the policy gain separately and see which one controls the slow mode, and print the diagonal gains per joint. If scaling the velocity or acceleration pathway alone removes the instability while scaling the position pathway does not, the targeted edit is on the joint_vel or joint_acc columns of W0 for those joints.

```python
import numpy as np

def closed_loop_scaled(K, obs, P, E, d, sq=1.0, sv=1.0, sa=1.0, rows=None):
    K2 = K.copy()
    G = obs_jac_q(obs)
    # scale pathways: position-like columns (everything that depends on q), velocity columns, acceleration columns
    poscols = np.r_[7:10, 10:31, 45:56]
    r = slice(0, 8) if rows is None else rows
    K2[r][:, poscols] = K[r][:, poscols] * sq
    K2[r][:, 31:38] = K[r][:, 31:38] * sv
    K2[r][:, 38:45] = K[r][:, 38:45] * sa
    return closed_loop(K2, obs, P, E, d)

# collect gains at descent states once
def collect(o, a, eps, offsets=(-30, -24, -18, -12, -6)):
    out = []
    for e in eps:
        tt = first_sustained_close(a, e)
        if tt is None or tt < 60: continue
        for off in offsets:
            ob = o[e, tt + off]; out.append((ob, policy_gain(W, ob)))
    return out
S_tg = collect(otg, atg, range(20)); S_tr = collect(otr, atr, range(20))

def scaled_summary(S, P, E, d, **kw):
    res = []
    for ob, K in S:
        K2 = K.copy(); poscols = np.r_[7:10, 10:31, 45:56]
        K2[:, poscols] *= kw.get('sq', 1.0); K2[:, 31:38] *= kw.get('sv', 1.0); K2[:, 38:45] *= kw.get('sa', 1.0)
        r, p, _ = closed_loop(K2, ob, P, E, d); res.append((r, p))
    res = np.array(res); un = res[:, 0] > 1.001
    return np.median(res[:, 0]), un.mean(), (np.median(res[un, 1]) if un.any() else np.nan)

print('Pathway scaling in the linear loop model (target plant, delay 2). Columns: median radius, fraction unstable, period')
print('%-28s | %-24s | %-24s' % ('scaling', 'target states', 'train states'))
for name, kw in [('none', {}), ('position x0.5', dict(sq=0.5)), ('position x0', dict(sq=0.0)), ('velocity x0.5', dict(sv=0.5)), ('velocity x0', dict(sv=0.0)),
                 ('acceleration x0.5', dict(sa=0.5)), ('acceleration x0', dict(sa=0.0)), ('vel+acc x0.5', dict(sv=0.5, sa=0.5)), ('vel+acc x0', dict(sv=0.0, sa=0.0)),
                 ('position x2', dict(sq=2.0)), ('velocity x2', dict(sv=2.0)), ('acceleration x2', dict(sa=2.0))]:
    a1 = scaled_summary(S_tg, P_tg, E_tg, 2, **kw); a2 = scaled_summary(S_tr, P_tg, E_tg, 2, **kw)
    print('%-28s | %.3f  %.2f  %5.1f       | %.3f  %.2f  %5.1f' % ((name,) + a1 + a2))

# diagonal gains per joint (action j w.r.t. own joint's position-like inputs, velocity, acceleration), median over states
def diag_gains(S):
    kq, kv, ka = [], [], []
    for ob, K in S:
        G = obs_jac_q(ob)
        kq.append(np.diag(K[:7] @ G)); kv.append(np.diag(K[:7, 31:38])); ka.append(np.diag(K[:7, 38:45]))
    return np.median(kq, 0), np.median(kv, 0), np.median(ka, 0)
for nm, S in [('target states', S_tg), ('train states', S_tr)]:
    kq, kv, ka = diag_gains(S)
    print('\n%s: median own-joint gains (clip applied: saturated joints show 0)' % nm)
    print('  d a_j / d q_j   (per rad)    :', kq.round(1))
    print('  d a_j / d v_j   (per rad/s)  :', kv.round(1))
    print('  d a_j / d acc_j (per rad/s^2):', ka.round(2))
# single-joint velocity-loop stability bound for reference: |d_v + d_a*k_v| < 1 without delay
print('\nno-delay velocity-loop chatter bound k_v < -(1+d_v)/d_a: train plant %.1f, target plant %.1f' % (-(1 + P_tr[:, 3].mean()) / P_tr[:, 2].mean(), -(1 + P_tg[:, 3].mean()) / P_tg[:, 2].mean()))
# gripper output sensitivity to the lateral joints' velocity and acceleration
g7v = np.median([K[7, 31:38] for ob, K in S_tg], 0); g7a = np.median([K[7, 38:45] for ob, K in S_tg], 0)
print('gripper output: d a7 / d v_j  :', g7v.round(2)); print('gripper output: d a7 / d acc_j:', g7a.round(3))
```