HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its plunge trigger regardless of the hand's gripper-frame height above the carton, so on the shorter carton the fingers close at its top edge; a veto on *starting* to close while rel z > 4.0 cm (lifted once the fingers have begun closing) makes contact land at ~2.5-3.7 cm in both environments.

Fix B (global grip bias) is inferior: delays are erratic (0-36 steps at −1.5) and it opens the gripper on 25% of recorded hold steps — it is not conditioned on height. I will build fix A with a finger-state gate added to the comparator (threshold rises by 4 m/m of finger closure, so once the fingers have started closing the veto is off — a hysteresis that prevents chattering and protects holds), using h0 unit 170 (smallest replacement cost in the critical phases) and h1 unit 137. Offline checks: joint actions should change only by the unit-replacement cost; gripper sign flips should occur only when fingers are open, rel z > 0.04 and the original policy wanted to close; recorded holds (fingers closed) must have zero flips; on target plunges the close should fire when the grip site is 1.5-3 cm below the shorter carton's top; and the start-of-episode gripper opening must be preserved.

```python
m60, s60 = NORM['obs_mean'][60], np.sqrt(NORM['obs_var'][60]+NORM['epsilon'])
m61, s61 = NORM['obs_mean'][61], np.sqrt(NORM['obs_var'][61]+NORM['epsilon'])
print('finger norm: mean', m60, m61, 'std', s60, s61)
def build_fixA2(alpha=50.0, beta=2.0, C=6.0, thr=0.040, k=4.0, q_open=0.040, u0=170, v1=137):
    Wm = {kk: load_original(kk).copy() for kk in NAMES}
    # comparator argument (metres): relz - thr - k*(q_open - qavg), qavg = (q60 - q61)/2 ; scaled by alpha/std2
    g = alpha/std2
    m0 = h0[:,u0].mean(); Wm['b1'] = Wm['b1'] + Wm['W1'][:,u0]*m0; Wm['W1'][:,u0] = 0
    Wm['W0'][u0,:] = 0
    Wm['W0'][u0,2] = g*std2                       # = alpha
    Wm['W0'][u0,60] = g*k*s60/2                   # +k*q60/2
    Wm['W0'][u0,61] = -g*k*s61/2                  # -k*q61/2  (q61 is negative mirror)
    Wm['b0'][u0] = g*(mean2 - thr - k*(q_open - (m60 - m61)/2))
    m1 = h1[:,v1].mean(); Wm['b2'] = Wm['b2'] + Wm['W2'][:,v1]*m1; Wm['W2'][:,v1] = 0
    Wm['W1'][v1,:] = 0; Wm['W1'][v1,u0] = beta; Wm['b1'][v1] = beta
    Wm['W2'][7,v1] = -C
    return Wm
WA2 = build_fixA2()
# sanity: comparator value on a few constructed inputs
def comp_val(Wm, relz, q):
    xx = np.zeros(64); xx[2] = relz; xx[60] = q; xx[61] = -q
    xn = normalize(xx[None,:])[0]
    return np.tanh(Wm['W0'][170] @ xn + Wm['b0'][170])
print('comparator (fingers open 0.040): relz 0.030/0.038/0.040/0.042/0.050 ->', [round(float(comp_val(WA2, r, 0.040)),3) for r in [0.03,0.038,0.04,0.042,0.05]])
print('comparator (fingers 0.037): relz 0.045/0.052/0.06 ->', [round(float(comp_val(WA2, r, 0.037)),3) for r in [0.045,0.052,0.06]], ' (fingers 0.024, relz 0.10):', round(float(comp_val(WA2, 0.10, 0.024)),3))
aA2 = policy_act(WA2, Oall); d2 = np.abs(aA2 - a_base)
print('max |delta| per output:', d2.max(0).round(3), ' mean:', d2.mean(0).round(4))
flip = (np.sign(aA2[:,7]) != np.sign(a_base[:,7])) & (np.abs(aA2[:,7]-a_base[:,7]) > 0.2)
qavg = (Oall[:,60]-Oall[:,61])/2
print('grip flips: %d; all with fingers open (qavg>0.036)? %s; min rel z at flips %.3f; orig closing at all flips? %s' % (flip.sum(), (qavg[flip]>0.036).all(), relz_all[flip].min(), (a_base[flip,7]>0).all()))
print('flips by phase:', {l: int((flip & (labs==l)).sum()) for l in np.unique(labs)})
hold_mask = np.array([l in ('grasp','lift','carry') for l in labs]) & (qavg < 0.034)
print('hold-phase (fingers closed) grip delta max: %.4f' % d2[hold_mask,7].max())
print('target plunges: close step, rel z, eefz-top(world):')
for e, tc in sorted(tc_tg.items()):
    o = TG['obs'][e]; aa = policy_act(WA2, o[tc:tc+40]); kk = np.where(aa[:,7] > 0)[0]; t = tc + (kk[0] if len(kk) else 39)
    print(f'  ep{e:2d} seed{seeds[e]:2d}: tc={tc} close@{t} relz={o[t,2]:.3f} eefz-top={o[t,51]-o[t,9]-0.0624:+.3f} fingers={o[t,60]:.3f}')
print('start of episode a7 (train ep0) orig:', a_base[:12,7].round(2), ' edited:', aA2[:12,7].round(2))
```