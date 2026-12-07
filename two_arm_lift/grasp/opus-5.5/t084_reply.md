HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. The resulting slipping or off-centre grasp is what makes episodes fail.

The per-yaw breakdown locates the residual lateness. The trained margin between closing and lift start is the same in every bin (5-7 steps), and the uncorrected target lag is a uniform 7 steps. What differs is the edit's offset just before the close onset: 0.52 for negative yaw against 0.30 for yaw ≥ +30. The edit therefore recovers only about 2.5 of the 7 lost steps there (lag 4.5) instead of 6-7. So the gate signal is under-activated in positive-yaw approaches; the physics requirement is not different. To find which part of the gate weakens, I will split the edit into its two terms: units 202/31 at amplitude 0.35, and unit 17 at amplitude 0.2. Before using the split, I check that recombining the terms reproduces the saved edit. For each yaw bin I compare each term's offset and the raw unit activations against their calibration medians. If one term carries the whole drop, its unit encodes something yaw-dependent, such as approach direction, and I would look for a less yaw-dependent unit. If both drop together, the approach states themselves differ and a gate change is the wrong lever.

```python
WA = two_term(0.35, 17, 0); WB = two_term(0, 17, 0.2); WAB = two_term(0.35, 17, 0.2)
print('two_term reproduces best_3:', max(np.abs(WAB[k]-Wc3[k]).max() for k in ['W2','b2']))
m17a, m17c = np.median(H[appr2_all,17]), np.median(H[hold_all,17])
z = 0.5*(H[:,202]+H[:,31]); print('calib: unit17 approach/hold', m17a.round(3), m17c.round(3), '| z(202,31) hold', np.median(z[hold_all]).round(3))
rows=[]
for e in range(100):
    if on[e] > 8:
        seg = obs_tr[e, on[e]-6:on[e]][None]
        hh = policy_forward(W_orig, seg[0])[4]
        rows.append((yrel[e], offset(WA,seg).mean(), offset(WB,seg).mean(), hh[:,17].mean(), hh[:,202].mean(), hh[:,31].mean(),
                     np.linalg.norm(obs_tr[e,on[e]-6:on[e],13:16],axis=1).mean(), obs_tr[e,on[e]-6:on[e],15].mean(),
                     np.linalg.norm(obs_tr[e,on[e]-6,54:57]-obs_tr[e,on[e]-1,54:57])/5))
rows=np.array(rows)
print('bin | n | offA(202,31) | offB(17) | h17 | h202 | h31 | d0 | dz(handle-eef) | eef speed m/step')
for lo_,hi_ in zip(bins[:-1],bins[1:]):
    m=(rows[:,0]>=lo_)&(rows[:,0]<hi_)
    print(f'[{lo_:+d},{hi_:+d}) {m.sum():3d} | '+' | '.join(f'{np.median(rows[m,j]):.3f}' for j in range(1,9)))
print('corr with yaw:', [np.corrcoef(rows[:,0],rows[:,j])[0,1].round(2) for j in range(1,9)])
```