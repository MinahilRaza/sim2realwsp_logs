HYPOTHESIS: The 2-step action delay pushes the policy's joint feedback loops past their stability limit (they were tuned at position gains of 34 to 111 per radian for an undelayed arm), producing a slow oscillation with a period of about 8 to 14 steps; during descent it makes the gripper close 1 to 2 cm too high, and during the hold it produces long runs of gripper-open commands that loosen or release the cube.

The hold phase shows the second failure mechanism clearly. In training the longest run of consecutive open commands while holding averages 1.6 steps; in the target it averages 8.6, and in episodes 11, 13 and 17 it reaches 18 to 32 steps with the finger gap swinging by 6 to 7.5 cm, meaning the cube was released and had to be grasped again. The loop model agrees with the recording here as well: at hold states the original policy has 75 percent unstable states under the target response with periods of 8 to 12 steps, 1 percent with kp 25 and no delay, and period-2 chatter under the training response. Lowering the action gain removes the slow mode: with the five lateral and wrist joints at 0.6 the unstable fraction is 0 at descent states and 1 to 10 percent at hold states, and with all seven arm joints at 0.5 it is 0 everywhere. A rough dead-time argument gives the same range: the loop's gain times dead time should be preserved, the dead time rises from about 0.08 s to 0.21 s and the arm's speed per unit action falls to 0.71, so the action gain should be about 0.39 / 0.71 = 0.55. Before fixing the joint set and the factor I will compute, per joint, the critical gain factor at which its own loop becomes marginal under the target response at descent and hold states, check which joints carry the residual slow modes, and test sensitivity to the delay being 1 or 3 steps. If joints 1 and 3 have critical factors below or near 1 in the hold, they belong in the edit too.

```python
import numpy as np

def siso_radius(kq, kv, ka, p, e, d, g):
    ca, cv, da, dv = p; eu, e1, e2 = e
    n = 4 + d; A = np.zeros((n, n))
    arow = np.zeros(n); arow[0] = g * kq; arow[1] = g * (kv + ka * e1); arow[2] = g * ka * e2; arow[3] = g * ka * eu
    if d == 0: urow = arow
    else: urow = np.zeros(n); urow[3 + d] = 1
    A[0, 0] = 1; A[0, 1] = cv; A[0] += ca * urow
    A[1, 1] = dv; A[1] += da * urow
    A[2, 1] = 1; A[3] = urow
    if d >= 1:
        A[4] = arow
        for i in range(1, d): A[4 + i, 3 + i] = 1
    ev = np.linalg.eigvals(A)
    ev = ev[np.abs(ev - 1) > 1e-9] if np.abs(kq) < 1e-9 else ev
    k = np.argmax(np.abs(ev)); ang = abs(np.angle(ev[k]))
    return abs(ev[k]), (2 * np.pi / ang if ang > 1e-6 else np.inf)

def g_crit(kq, kv, ka, p, e, d):
    gs = np.geomspace(0.05, 8, 120)
    r = np.array([siso_radius(kq, kv, ka, p, e, d, g)[0] for g in gs])
    bad = np.where(r > 1.0005)[0]
    if len(bad) == 0: return np.inf, np.nan
    g0 = gs[bad[0]]
    return g0, siso_radius(kq, kv, ka, p, e, d, g0)[1]

def own_gains(states, Gfn, unclipped=True):
    out = []
    h = 0.02 * sig
    for ob in states:
        Ap = policy_forward(W, ob[None] + np.diag(h))[5]; Am = policy_forward(W, ob[None] - np.diag(h))[5]
        K = ((Ap - Am) / (2 * h[:, None])).T
        pre = policy_forward(W, ob[None])[5][0]
        G = Gfn(ob)
        out.append((np.diag(K[:7] @ G), np.diag(K[:7, 31:38]), np.diag(K[:7, 38:45]), np.abs(pre[:7]) > 1))
    return out

def crit_table(states, Gfn, P, E, d, label):
    og = own_gains(states, Gfn)
    gc = np.full((len(og), 7), np.nan); pr = np.full((len(og), 7), np.nan)
    for i, (kq, kv, ka, sat) in enumerate(og):
        for j in range(7):
            if sat[j]: continue
            gc[i, j], pr[i, j] = g_crit(kq[j], kv[j], ka[j], P[j], E[j], d)
    fin = np.where(np.isfinite(gc), gc, 8.0)
    print('%s' % label)
    print('   median critical gain factor per joint:', np.round(np.nanmedian(fin, 0), 2))
    print('   10th percentile                      :', np.round(np.nanpercentile(fin, 10, 0), 2))
    print('   fraction of states with factor < 1   :', np.round(np.nanmean(fin < 1, 0), 2))
    print('   median period at critical gain       :', np.round(np.nanmedian(pr, 0), 1))
    print('   fraction of states saturated         :', np.round(np.mean([s[3] for s in og], 0), 2))
    return fin

D_tg = [ob for ob, K in S_tg]; D_tr = [ob for ob, K in S_tr]
print('Per-joint own-loop critical gain factor (g such that the loop is marginal; < 1 means unstable as trained)\n')
c1 = crit_table(D_tr, obs_jac_q, P_tr, E_tr, 0, 'DESCENT train states, train plant (delay 0)')
c2 = crit_table(D_tr, obs_jac_q, P_tg, E_tg, 2, 'DESCENT train states, target plant (delay 2)')
c3 = crit_table(D_tg, obs_jac_q, P_tg, E_tg, 2, 'DESCENT target states, target plant (delay 2)')
c4 = crit_table(H_tr, obs_jac_hold, P_tr, E_tr, 0, 'HOLD train states, train plant (delay 0)')
c5 = crit_table(H_tr, obs_jac_hold, P_tg, E_tg, 2, 'HOLD train states, target plant (delay 2)')
c6 = crit_table(H_tg, obs_jac_hold, P_tg, E_tg, 2, 'HOLD target states, target plant (delay 2)')
c7 = crit_table(H_tr, obs_jac_hold, P_tg, E_tg, 1, 'HOLD train states, kp25 + delay 1')
c8 = crit_table(H_tr, obs_jac_hold, P_tg, E_tg, 3, 'HOLD train states, kp25 + delay 3')
c9 = crit_table(H_tr, obs_jac_hold, P_tg, E_tg, 0, 'HOLD train states, kp25 + delay 0')

# dead-time rule of thumb
tau_tr = -0.05 / np.log(P_tr[:, 3].mean()); tau_tg = -0.05 / np.log(P_tg[:, 3].mean())
T_tr, T_tg = 0.025 + tau_tr, 0.025 + 0.10 + tau_tg
Gss_tr = P_tr[:, 2].mean() / (1 - P_tr[:, 3].mean()); Gss_tg = P_tg[:, 2].mean() / (1 - P_tg[:, 3].mean())
print('\ndead time train %.3f s, target %.3f s ; steady speed per unit action train %.3f, target %.3f rad/s' % (T_tr, T_tg, Gss_tr, Gss_tg))
print('gain factor preserving (loop gain x dead time): %.2f' % ((T_tr / T_tg) * (Gss_tr / Gss_tg)))
```