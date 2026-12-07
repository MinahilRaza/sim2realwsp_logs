HYPOTHESIS: The weaker target gripper fingers are pinned by the lever under the policy's advance push. The policy cannot back off because it reads aperture only from finger 2 (target-only deep jams). In hold, the lever forces a one-sided grip that the policy reads as "closed", so it pulls less (ep1 sag).

The regression shows A1's grasp-stage side effect is benign or helpful. In grasp and turn states, a positive lateral push reduces finger asymmetry (slope -0.07 mm per 10 mm push in training, -0.16 in target, both significant). So A1's +13 mm push in grasp states re-centres the lever and works against the one-sided grip that forms quickly in the target (asymmetry grows +0.35 mm/step during target pull versus +0.115 in training). Pull and hold show no relation. These are observational correlations, but the direction matches the physics. A1 therefore remains the chosen fix. Alpha = 0.5 is too weak for deep jams, the B reflex barely moved them, and C/C' output-strength edits depend on pre-clip saturation and change lateral motion in all phases. Next I will check that A1's 6% lower turn effort does not matter, by comparing turn durations between matched training and target episodes. I will also re-save the A1 edit from the original weights in this session, so the audit can trace the submitted edit to one code run, and confirm it equals /work/best_1. The edit can be kept if target turn durations are not much longer than in training, since the 6% effort reduction would then cost only a few steps.

```python
ts_tr = turn_stats(Otr, Atr, range(20)); ts_tg = turn_stats(Otg, Atg, range(20))
m_ = ts_tr.merge(ts_tg, on='ep', suffixes=('_tr','_tg'))
print(m_[['ep','t02_tr','t02_tg','dur_tr','dur_tg','g1_tr','g1_tg','g2_tr','g2_tg']].to_string(index=False))
ok = (m_.dur_tr>0)&(m_.dur_tg>0)
print('median turn duration (0.2->1.4 rad): train %.0f, target %.0f steps' % (m_.dur_tr[ok].median(), m_.dur_tg[ok].median()))
# per-episode turn effort orig vs A1 in target turning states
te=[]
for e in range(20):
    m = ph_tg[e]==1
    if m.sum()<5: continue
    S_=Otg[e][m]
    te.append((e, round(effort(S_, Wor, J_turn, u_turn)[0],1), round(effort(S_, W_A1, J_turn, u_turn)[0],1)))
print('target turn effort per ep (orig, A1):', te)
# final save of A1 recomputed from original weights in this session
W_final = build_alpha(1.0)
save_edit('W0', W_final['W0']); save_edit('b0', W_final['b0'])
print('saved; edited =', edited())
for n in ['W0','b0']:
    print(n, 'equals best_1:', np.array_equal(load(n), np.load(f'/work/best_1/{n}.npy')), '| max diff:', np.abs(load(n)-np.load(f'/work/best_1/{n}.npy')).max())
```