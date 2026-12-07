HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's approach is one fixed diagonal motion timed for the training geometry, so from the same home pose it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; its absolute hold height also leaves a thinner lift margin.

Run 55 located the interaction precisely. In the recorded lift and hold steps the phase projection does not vary with pot height (about -0.05 in every height bin), so the natural lift is safe. But component B shifts the projection on target states by about -0.11 in all grasped phases (to -0.11 to -0.19), because the direction was built on the original network's h1 and is sensitive to the perceived arm height (robots lowered 2.8 cm gives -0.23). With gammas of 3.26 and 2.26 that is a constant push-down bias of about +0.4 to +0.6 on robot0's shoulder and +0.3 to +0.4 on robot1's during the target lift and hold, which run 54 showed cuts robot0's lifting effort by more than half. The fix is to rebuild the delay direction on the h1 of the network that already contains B, and to project out the grasped-phase class means of both environments (grasp, lift, hold, under B) and the hold-height displacement. The checks before using it: the projection should be about 1 on early states of both environments, within about +-0.05 on the median and flat across height in grasped states, the hold footprint (gamma times projection) should stay well below the natural 0.23 command fluctuation, and the predictor should still give the run-50 clean-touchdown shares.

```python
HB_tr = Hf(obs_tr, W_B).reshape(100, 500, 256); HB_tg = Hf(obs_tg, W_B).reshape(20, 500, 256)
def phase_masks(obs, phases, b):
    gboth = phases[:, :, 2].astype(bool) & phases[:, :, 3].astype(bool); hgt = obs[:, :, 2] - b - 0.8
    return dict(grasp=gboth & (hgt < 0.02), lift=gboth & (hgt >= 0.02) & (hgt < 0.10), hold=gboth & (hgt >= 0.10))
M_tr = phase_masks(obs_tr, tr['phases'], 0.07); M_tg = phase_masks(obs_tg, tg['phases'], 0.084)
cmB = dict(early_tr=HB_tr[:, 3:13].reshape(-1, 256).mean(0), early_tg=HB_tg[:, 3:13].reshape(-1, 256).mean(0),
           close_tr=HB_tr[:, 33:42].reshape(-1, 256).mean(0), post_tr=HB_tr[:, 42:50].reshape(-1, 256).mean(0),
           tlift_tr=HB_tr[:, 50:91].reshape(-1, 256).mean(0), thold1_tr=HB_tr[:, 91:150].reshape(-1, 256).mean(0), thold_tr=HB_tr[:, 150:].reshape(-1, 256).mean(0))
for k in ('grasp', 'lift', 'hold'):
    cmB[f'{k}_tr'] = HB_tr[M_tr[k]].mean(0); cmB[f'{k}_tg'] = HB_tg[M_tg[k]].mean(0)
    print(f'class {k}: n train {M_tr[k].sum()}, n target {M_tg[k].sum()}')
hup = Hf(raise_system(oh_r, 0.028), W_B).mean(0); hdn = Hf(raise_system(oh_r, -0.028), W_B).mean(0)
hup_t = Hf(raise_system(oh_t, 0.028), W_B).mean(0); hdn_t = Hf(raise_system(oh_t, -0.028), W_B).mean(0)
m_hi2 = 0.5 * (cmB['early_tr'] + cmB['early_tg']); m_lo2 = cmB['close_tr']
ortho2 = [cmB[k] - m_lo2 for k in ('post_tr', 'tlift_tr', 'thold1_tr', 'thold_tr', 'grasp_tr', 'lift_tr', 'hold_tr', 'grasp_tg', 'lift_tg', 'hold_tg')] + [hup - hdn, hup_t - hdn_t]
d_B = make_dir2(m_hi2, m_lo2, ortho2); mref_B = m_lo2
print(f'|d_B| {np.linalg.norm(d_B):.3f} (old d_n {np.linalg.norm(d_n):.3f}); cos(d_B, d_n) {cosv(d_B, d_n):+.2f}; raw contrast kept {1/np.linalg.norm(d_B)/np.linalg.norm(m_hi2 - m_lo2):.2f}')
phiB = lambda Hh: (Hh - mref_B) @ d_B
PB_tr = phiB(HB_tr); PB_tg = phiB(HB_tg)
print('early t3-12: train', pct(PB_tr[:, 3:13]), '| target', pct(PB_tg[:, 3:13]))
for k in ('grasp', 'lift', 'hold'):
    print(f'{k:6s}: train {pct(PB_tr[M_tr[k]])} | target {pct(PB_tg[M_tg[k]])}')
for nm, sl in (('t13-20', slice(13, 21)), ('t21-30', slice(21, 31)), ('t31-40', slice(31, 41)), ('t41-50', slice(41, 51)), ('t51-90', slice(51, 91)), ('t91-150', slice(91, 151)), ('t151-499', slice(151, 500))):
    print(f'train recorded {nm:9s} {pct(PB_tr[:, sl])} | target succ {pct(PB_tg[succ_t][:, sl])} | target fail {pct(PB_tg[~succ_t][:, sl])}')
for lab, oh_ in (('TRAIN hold', oh_r), ('TARGET hold', oh_t)):
    print(f'  synthetic height sweep {lab}: ' + ' '.join(f'{dz*100:+.1f}cm {np.median(phiB(Hf(raise_system(oh_, dz) if dz else oh_, W_B))):+.3f}' for dz in (-0.042, -0.028, -0.014, 0.0, 0.014, 0.028, 0.042)))
# synthetic approach sets (training geometry, W_B): contrast as before
for k, v in dict(misaligned_moving=OA, misaligned_hover=OMH, raised4cm=O_up, lowered3cm=O_dn, both_aligned=OBB, both_aligned_hover=OH).items():
    print(f'  {k:20s} {pct(phiB(Hf(v, W_B)))}')
```