HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower); the gripper read-out must start closing earlier in the approach and must issue the open command when the carton is roughly 16 carry-steps before the usual release point, and the fix has to work through the sign-integrating gripper despite the policy's step-to-step dithering.

The per-episode view explains the weak grasp results: for far cartons the approach feature works (grip delay +10 → +2 with α = 1, opening deficit at lift 19.5 → 0 mm), but for near cartons the recorded training trajectories contain a period-2 dither (gripper output and hidden units alternate sign every step, driven by the arm's own oscillating velocities and accelerations), so the replay on training trajectories gives zero net closing there no matter what I add. That dither belongs to the fast-gripper closed loop, so for near and middle cartons the training-trajectory replay is not a faithful test; the real target rollouts, where near cartons do pre-close, are the right evidence for the approach. The three-unit and eight-unit features are also too noisy per step. I will therefore (1) define the desired gripper command for the slow gripper from the gripper model (close-start = training grip step minus the closing time from fully open; open-start = training release step minus the unwinding time), (2) select larger sets of phase units by an explicit rule on these windows and weight them equally (a vote), and (3) measure per-step separation of the votes. This run builds the windows and the unit votes and reports their separation; no edit is saved yet.

```python
# desired command windows for the slow gripper (from the gripper model): per training episode
S_T = 0.06
K = {k: [] for k in ['K0', 'K1', 'K2', 'K3', 'K4']}     # lists of (ep, t)
WIN = {}
for e, r0 in REF.items():
    wg = r0['wg'] * 1000
    N_c = int(round((80 - wg) / 2.4 + 2))            # steps of continuous closing from fully open to the carton width (+2 start-up lag)
    N_r = int(round((wg / 40) / S_T))                 # steps of unwinding from saturated close to the held width
    t_cs = r0['t_ct'] - N_c; t_os = r0['t_rel'] - N_r
    WIN[e] = dict(t_cs=t_cs, t_os=t_os, N_c=N_c, N_r=N_r)
    K['K0'] += [(e, t) for t in range(10, t_cs - 5)]
    K['K1'] += [(e, t) for t in range(t_cs, min(tc_tr[e], r0['t_ct']))]
    K['K2'] += [(e, t) for t in range(r0['t_ct'] + 2, t_os - 6)]
    K['K3'] += [(e, t) for t in range(t_os, to_tr[e])]
    K['K4'] += [(e, t) for t in range(r0['t_rel'] + 1, min(r0['t_rel'] + 40, 500))]
print('window sizes:', {k: len(v) for k, v in K.items()})
print('N_c (closing lead needed) median', np.median([w['N_c'] for w in WIN.values()]), ' N_r (unwinding lead) median', np.median([w['N_r'] for w in WIN.values()]))
print('close-start relative to lift onset: median', np.median([WIN[e]['t_cs'] - tl_tr[e] for e in WIN]), ' open-start relative to original open cmd: median', np.median([WIN[e]['t_os'] - to_tr[e] for e in WIN]))
def hset(name, eps=None):
    idx = [(e, t) for (e, t) in K[name] if eps is None or e in eps]
    return H1_tr[[i[0] for i in idx], [i[1] for i in idx]]
HK = {k: hset(k) for k in K}; MK = {k: v.mean(0) for k, v in HK.items()}
print('original a7 mean per window:', {k: round(float(MK[k] @ w7 + b7), 2) for k in K}, ' share positive:', {k: round(float(((HK[k] @ w7 + b7) > 0).mean()), 2) for k in K})

def auc(a, b):
    """probability that a random sample of a exceeds a random sample of b"""
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([a, b])); n1 = len(a)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(b))

# unit votes
tau = 0.6
dC = MK['K1'] - MK['K0']; dR = MK['K3'] - MK['K2']
# close vote: units that separate the pre-close window from the earlier approach
U_C = np.where(np.abs(dC) >= tau)[0]; S_C = np.sign(dC[U_C])
# release vote: units that separate the pre-release window from the hold AND keep their hold state through approach and pre-close
keep = (np.sign(MK['K0'] - (MK['K2'] + MK['K3']) / 2) == np.sign(MK['K2'] - MK['K3'])) & (np.sign(MK['K1'] - (MK['K2'] + MK['K3']) / 2) == np.sign(MK['K2'] - MK['K3']))
U_R = np.where((np.abs(dR) >= tau) & keep)[0]; S_R = np.sign(dR[U_R])
print(f'\nclose-vote units ({len(U_C)}):', U_C.tolist())
print(f'release-vote units ({len(U_R)}):', U_R.tolist())
vote = lambda H, U, S: (H[..., U] * S).mean(-1)
print('\nvote means per window          K0     K1     K2     K3     K4')
print(' close vote  : ' + ' '.join(f'{vote(HK[k], U_C, S_C).mean():+6.2f}' for k in K) + '   std within: ' + ' '.join(f'{vote(HK[k], U_C, S_C).std():.2f}' for k in K))
print(' release vote: ' + ' '.join(f'{vote(HK[k], U_R, S_R).mean():+6.2f}' for k in K) + '   std within: ' + ' '.join(f'{vote(HK[k], U_R, S_R).std():.2f}' for k in K))
print(' old 3-unit approach feature: ' + ' '.join(f'{HK[k][:, U_APP].mean():+6.2f}' for k in K) + '   std: ' + ' '.join(f'{HK[k][:, U_APP].mean(-1).std():.2f}' for k in K))
print(' old 8-unit release feature : ' + ' '.join(f'{vote(HK[k], U_REL, SIG_REL).mean():+6.2f}' for k in K) + '   std: ' + ' '.join(f'{vote(HK[k], U_REL, SIG_REL).std():.2f}' for k in K))
print('\nper-step separation (AUC): close vote K1 vs K0:', round(auc(vote(HK['K1'], U_C, S_C), vote(HK['K0'], U_C, S_C)), 3), ' | old 3-unit:', round(auc(HK['K1'][:, U_APP].mean(-1), HK['K0'][:, U_APP].mean(-1)), 3),
      ' | original a7:', round(auc(HK['K1'] @ w7, HK['K0'] @ w7), 3))
print('                           release vote K3 vs K2:', round(auc(vote(HK['K3'], U_R, S_R), vote(HK['K2'], U_R, S_R)), 3), ' | old 8-unit:', round(auc(vote(HK['K3'], U_REL, SIG_REL), vote(HK['K2'], U_REL, SIG_REL)), 3),
      ' | original a7 (negated):', round(auc(-(HK['K3'] @ w7), -(HK['K2'] @ w7)), 3))
```