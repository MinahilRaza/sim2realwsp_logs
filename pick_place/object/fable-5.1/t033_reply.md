HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy closes the gripper on its plunge trigger regardless of the hand's gripper-frame height above the carton, so on the shorter carton the fingers close at its top edge; a veto on starting to close while rel z > 4.0 cm (released once the fingers begin closing) makes contact land at ~2.5-3.7 cm in both environments.

With fingers forced open, the veto delays the close on the recorded target plunges to rel z ≈ 0.035-0.037 (1.6-3.9 cm below the shorter carton's top) in 10/15 cases; the remaining cases closed above threshold because in those recorded states (hand already stalled, lift-state grip drive 4-7) C = 6 was overcome — so I raise C to 10, sharpen the comparator (α = 100, so the residual veto 3 mm below threshold is ≈ 0.03 instead of 1.1) and use k = 2.5. Holds are untouched (open fraction 0.092 vs 0.093), release is only reinforced (99% open vs 62%). Before saving I choose the h0 unit to repurpose by the smallest change it causes in the commanded hand motion (Jacobian-mapped vertical/horizontal command) during approach and plunge, then rebuild and re-run the key checks with the final parameters.

```python
pre_pl = np.array([l in ('pre','plunge') for l in labs])
idx_pp = np.where(pre_pl)[0][::4]
Jz = np.array([jac(Oall[i,14:21]) for i in idx_pp])  # (n,3,7)
base_disp = np.einsum('nij,nj->ni', Jz, 0.0088*a_base[idx_pp,:7])
print('unit: mean |delta dz| (mm/step), mean |delta dxy|, max |delta dz| during approach+plunge')
for u in [170, 31, 75, 184, 241, 86, 121]:
    m = h0[:,u].mean(); pre1_mod = pre1_all[idx_pp] + np.outer(m - h0[idx_pp,u], W1[:,u])
    out_mod = np.clip(np.tanh(pre1_mod) @ W['W2'].T + W['b2'], -1, 1)
    disp = np.einsum('nij,nj->ni', Jz, 0.0088*out_mod[:,:7]); dd = disp - base_disp
    print(f'  {u:3d}: dz {1000*np.abs(dd[:,2]).mean():.3f}  dxy {1000*np.linalg.norm(dd[:,:2],axis=1).mean():.3f}  max dz {1000*np.abs(dd[:,2]).max():.2f}')
# final parameters build
WA4 = build_fixA2(alpha=100.0, beta=2.0, C=10.0, thr=0.040, k=2.5)
print('comparator (fingers 0.040): relz 0.036/0.038/0.039/0.040/0.041/0.042 ->', [round(float(comp_val(WA4, r, 0.040)),3) for r in [0.036,0.038,0.039,0.04,0.041,0.042]])
print('comparator (fingers 0.038, relz 0.045):', round(float(comp_val(WA4, 0.045, 0.038)),3), '(fingers 0.037, relz 0.0475):', round(float(comp_val(WA4, 0.0475, 0.037)),3), '(fingers 0.024, relz 0.08):', round(float(comp_val(WA4, 0.08, 0.024)),3))
aA4 = policy_act(WA4, Oall); d4 = np.abs(aA4 - a_base)
print('max |delta| per output:', d4.max(0).round(3), ' mean (relevant phases):', d4[relevant].mean(0).round(4))
print('TARGET plunges fingers forced open (C=10): rel z at edited close:')
res = []
for e, tc in sorted(tc_tg.items()):
    o = TG['obs'][e]; seg = fingers_open(o[tc:tc+26]); aa = policy_act(WA4, seg); kk = np.where(aa[:,7] > 0)[0]
    res.append((e, tc+kk[0] if len(kk) else -1, o[tc+kk[0],2] if len(kk) else np.nan, o[tc:tc+26,2].min()))
print([(e, t, round(float(r),3), round(float(mn),3)) for e,t,r,mn in res])
aH4 = policy_act(WA4, Hold_obs); print('HOLD frac a7<0 orig %.3f edited %.3f' % ((aH0[:,7]<0).mean(), (aH4[:,7]<0).mean()))
```