HYPOTHESIS: The main cause is the target controller's ±0.15 per-component velocity cap (half of the trained ±0.3), which distorts the direction and curvature of the base commands and halves their speed. Together with the real Spot's longer actuation lag (vy 0.5 s), this warps the paths of a strongly self-latching policy. Fix A+B restores direction fidelity and makes the target look like time-scaled training to the policy.

With B, the target's doubled velocity readings match the training medians closely (vx 0.185 vs 0.139, vy 0.284 vs 0.277, wz 0.272 vs 0.267), while undoubled readings sit at half the training level. Only the 99th-percentile tails (real-robot transients) exceed training somewhat, and the network's low sensitivity to these inputs makes that harmless. So B restores the trained input distribution, and I will save A+B as the current best (velocity output rows × 0.5, last_action velocity columns × 2, base velocity input columns vx, vy, wz × 2). I will check that the saved tensors reproduce the intended network exactly on recorded data, and that only W0, W3 and b3 differ from the original, in exactly the intended rows and columns. I will also copy the edit to /work/best_2 and update the notes. If the saved weights match the in-memory WAB and every other entry equals the original, the edit is clean and auditable.

```python
save_edit('W0', WAB['W0']); save_edit('W3', WAB['W3']); save_edit('b3', WAB['b3'])
shutil.copytree('/work/edited','/work/best_2',dirs_exist_ok=True)
Wcur=current_weights()
for n in NAMES:
    d=np.abs(Wcur[n]-W_orig[n]); print(n, 'changed entries', int((d>0).sum()), 'of', d.size)
dW0=np.abs(Wcur['W0']-W_orig['W0'])>0; print('W0 changed columns', np.where(dW0.any(0))[0])
dW3=np.abs(Wcur['W3']-W_orig['W3'])>0; print('W3 changed rows', np.where(dW3.any(1))[0])
Xe=Otg[::3].copy(); Xe[:,34:37]*=0.5
print('saved == WAB on target obs:', np.abs(fwd(Wcur,Xe)-fwd(WAB,Xe)).max())
open('/work/notes.md','a').write("""
- Fix L (latch weakening, W0[:,35:37]*lam on top of A+B): lam .9/.8/.7 releases 0% of over-rotation pushes (vy<-2,e<-5,gd<.4: n=6042), flips vy decisions 0.1-1.9% target / 0.3-2.1% train -> ineffective + disruptive. Rejected.
- B check: target x2 velocity medians (.185,.284,.272) ~ train (.139,.277,.267); B never flips a base-output sign; mean |da| <= .03 in all phases.
- Mocap lags measured body velocity by ~2 steps (0.04 s): minor.
- Latched segments last ~2x longer in target (median 6.9 s vs 3.3 s); zeroing vel last_action collapses vy from -5..-8 to -0.4 (pushes held by self-feedback).
## CURRENT BEST: Fix A+B saved in /work/edited and /work/best_2 (W3[0:3]*.5, b3[0:3]*.5, W0[:,34:37]*2, W0[:,[0,1,5]]*2).
""")
```