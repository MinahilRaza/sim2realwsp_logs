HYPOTHESIS: The target cube is about 3x heavier, so the arm sags under load in holds, and the cube is not pushed to the finger centre during grasping, leaving an off-centre clamp whose sideways-error reading (g2c_y, finger asymmetry) and tilt reading drive the hand down or freeze it.

With both phases of the fast action cycle averaged, the equilibrium model validates. The load level balanced by the original policy is +0.057 on average in target holds and +0.023 in training holds, matching my earlier independent estimates of 0.058 and 0.020. On that basis the edit raises the recorded target holds by +3.9 mm on average. The two marginal ones go from 43.1 to 50.2 mm (ep1) and from 43.7 to 50.6 mm (ep2), so the smallest recorded margin grows from about 3 mm to about 10 mm. Only ep3 goes down (67.6 to 63.9 mm), and training twins rise by +2.2 mm on average.

The static load alone explains only about 2 mm of sag, so most of the deficit in ep1 and ep2 comes from how the grasp differs under the heavy cube, namely finger asymmetry and tilt. I want to know which part of the edit supplies which share of the gain, so I will rerun the equilibrium calculation with each component alone: load feed-forward, finger and y-offset reading, and tilt reading. I will also apply it to all continuous training holds as a wider robustness check, asking where each grasp would sit under the heavy load with original and edited weights. If one component gives a negative shift across many holds, it should be reconsidered.

```python
import numpy as np
orig = {n: load_original(n) for n in ['W0','b0','W1','b1','W2','b2']}; ed = current_weights()
mu_ = np.asarray(NORM['obs_mean']) if 'obs_mean' in NORM else None
sd_ = np.sqrt(np.asarray(NORM['obs_var']) + float(NORM['epsilon']))
# check normalisation constants reproduce normalize()
ot = otg[3, 200:203]
print('normalisation check (max abs err):', np.abs(np.clip((ot - mu_)/sd_, -float(NORM['clip_obs']), float(NORM['clip_obs'])) - normalize(ot)).max())
# component variants built from the saved edit
b0_E1 = -(orig['W0'][:, 3]*mu_[3]/sd_[3] + orig['W0'][:, 4]*mu_[4]/sd_[4])     # constant for an upright cube (tilt components = 0)
def variant(kind):
    W = {k: v.copy() for k, v in orig.items()}
    if kind in ('F2', 'all'):
        W['W2'] = ed['W2'].copy(); W['b2'] = ed['b2'].copy()
    if kind in ('E1', 'inputs', 'all'):
        W['W0'][:, 3:5] = ed['W0'][:, 3:5]; W['b0'] = W['b0'] + b0_E1
    if kind in ('GS', 'inputs', 'all'):
        W['W0'][:, 56:58] = ed['W0'][:, 56:58]; W['b0'] = W['b0'] + (ed['b0'] - orig['b0'] - b0_E1)
    return W
Vall = variant('all')
print('variant("all") equals saved edit: W0 %.2e b0 %.2e W2 %.2e b2 %.2e' % tuple(np.abs(Vall[k]-ed[k]).max() for k in ['W0','b0','W2','b2']))
print('E1 check: edited W0 tilt columns max abs', np.abs(ed['W0'][:, 3:5]).max())
VAR = {k: variant(k) for k in ['F2', 'GS', 'E1', 'inputs', 'all']}
dzs = np.arange(-14, 29, 2) / 1000.0; i0 = int(np.argmin(np.abs(dzs)))
def crossing(curve, level):
    out = []
    for j in range(len(dzs)-1):
        a_, b_ = curve[j]-level, curve[j+1]-level
        if a_ >= 0 and b_ < 0: out.append(1000*(dzs[j] + (dzs[j+1]-dzs[j])*a_/(a_-b_)))
    if not out:
        return -14.0 if curve[0] < level else 28.0     # outside the scanned range: clamp
    return out[int(np.argmin(np.abs(out)))]
def curves_multi(o, Ws):
    C = {k: np.zeros(len(dzs)) for k in Ws}
    for j, dz in enumerate(dzs):
        oc, _ = shift_b(o, dz)
        J = jac(oc[:, 10:17])[:, 2, :]
        for k, W in Ws.items():
            C[k][j] = np.einsum('nj,nj->n', J, policy_act(W, oc)[:, :7]).mean()
    return C
Ws = dict(orig=orig, **VAR)
print('\nTARGET holds: equilibrium shift (mm) by component, at the load level the original policy balanced')
print(' ep | level | F2 only | finger/y reading (G1+S1) | tilt reading (E1) | all input edits | full edit | tilt deg, finger midpoint mm, g2c_y mm (late)')
T = []
for e in [1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 17, 19]:
    o = otg[e, 480:500]; C = curves_multi(o, Ws); lvl = C['orig'][i0]
    sh = [crossing(C[k], lvl) for k in ['F2', 'GS', 'E1', 'inputs', 'all']]
    T.append([e, lvl] + sh)
    print(f' {e:2d} | {lvl:+.3f} | {sh[0]:+5.1f} | {sh[1]:+5.1f} | {sh[2]:+5.1f} | {sh[3]:+5.1f} | {sh[4]:+5.1f} | tilt {tilt_deg(o).mean():4.1f}, midpoint {1000*(o[:,56]+o[:,57]).mean()/2:+5.1f}, g2c_y {1000*o[:,8].mean():+5.1f}')
T = np.array(T)
print(' mean shifts: F2 %+.1f | G1+S1 %+.1f | E1 %+.1f | inputs %+.1f | all %+.1f' % tuple(T[:, 2:].mean(0)))
# all continuous training holds
rows = []
for e in range(100):
    cz = otr[e, :, 2] - 0.8
    if not ((cz[-40:] > 0.03).all() and (cz[130:170] > 0.03).all()): continue
    o = otr[e, 480:500]; C = curves_multi(o, {'orig': orig, 'all': ed}); lvl = C['orig'][i0]
    cz_end = 1000*cz[480:].mean()
    rows.append((e, lvl, cz_end, crossing(C['all'], lvl), crossing(C['orig'], lvl + 0.038), crossing(C['all'], lvl + 0.038)))
Rr = np.array(rows)
print(f'\nTRAIN holds (n={len(Rr)}): level mean {Rr[:,1].mean():+.3f} (sd {Rr[:,1].std():.3f}) | end cube z: mean {Rr[:,2].mean():.1f}, 5th pct {np.percentile(Rr[:,2],5):.1f}, min {Rr[:,2].min():.1f} mm')
print(f'  edit shift at train load: mean {Rr[:,3].mean():+.1f}, min {Rr[:,3].min():+.1f}, 5th pct {np.percentile(Rr[:,3],5):+.1f}, max {Rr[:,3].max():+.1f} mm; holds lowered by more than 2 mm: {(Rr[:,3] < -2).sum()}')
print(f'  same grasps under the heavy load (+0.038): original {Rr[:,4].mean():+.1f} mm (min {Rr[:,4].min():+.1f}) | edited {Rr[:,5].mean():+.1f} mm (min {Rr[:,5].min():+.1f}, 5th pct {np.percentile(Rr[:,5],5):+.1f})')
zo = Rr[:,2] + Rr[:,4]; ze = Rr[:,2] + Rr[:,5]
print(f'  predicted end cube z under heavy load: original min {zo.min():.1f}, n<45mm {(zo<45).sum()}, n<40mm {(zo<40).sum()} | edited min {ze.min():.1f}, n<45mm {(ze<45).sum()}, n<40mm {(ze<40).sum()}')
print('  lowest five training holds (ep, end cube z, edit shift at train load):', [(int(r[0]), round(r[2],1), round(r[3],1)) for r in Rr[np.argsort(Rr[:,2])[:5]]])
```