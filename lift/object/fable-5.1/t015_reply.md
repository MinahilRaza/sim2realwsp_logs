HYPOTHESIS: the target cube is ~17-20% larger; the correspondingly wider finger spacing while holding is read by the network as "not yet grasped" and suppresses its lift command, so the heavier cube hovers lower and sags below 0.84 m; a secondary mode is a finger landing on the top of the wider cube because the descent barely corrects lateral error along the finger axis.

The last run had a sign error in the "keep open fixed" variant: to map the target hold width (q=0.0245) onto the training one (0.0205) while leaving the fully-open limit (0.04) unchanged, the slope about the open point must be 1.258 (>1), not 0.855 — the s=0.855 keep-open variant actually moved the perceived fingers toward open and so lowered the lift command slightly, as observed. The pure scaling s=0.855 did raise the target hover lift command (0.00043→0.00057) but also changes the approach actions (mean |Δa| 0.09, a7 more negative) because the open limit is perceived as 6.8 cm. I will now evaluate the corrected affine variant (slopes 1.258 and 1.4 about the open point) with the same offline checks: approach actions unchanged (|Δa|≈0), target hover lift command up toward the ~0.0008 seen with direct substitution, modest changes at onset.

```python
for s, keep in [(1.258,True),(1.4,True),(1.6,True),(0.855,False)]:
    W0n,b0n = remap_qpos(s, keep); Wd = with_edit(W0n,b0n)
    print('--- s=%.3f keep_open=%s  (q=0.0245 -> %.4f, q=0.035 -> %.4f, q=0.0 -> %.4f) ---'%(s,keep, s*0.0245+(1-s)*0.04*keep, s*0.035+(1-s)*0.04*keep, (1-s)*0.04*keep))
    for n,O in sets.items():
        A2 = act_w(Wd,O); A1 = base[n]
        print('  %-16s mean|da|=%.4f max|da|=%.3f  vz %.5f->%.5f  a7 %+.3f->%+.3f' % (n, np.abs(A2-A1).mean(), np.abs(A2-A1).max(), vz(A1).mean(), vz(A2).mean(), A1[:,7].mean(), A2[:,7].mean()))
    # per-episode target hover vz change
    v_eps = [vz(act_w(Wd, otg[i,-100:,:])).mean() for i in held_eps]
    print('  target hover vz per ep:', np.round(v_eps,5))
```