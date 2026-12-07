HYPOTHESIS: The 1.2x larger target pot puts its handles 2.8 cm higher relative to both the table and the pot bottom, but the policy uses absolute heights learned for the training pot. Its approach descent drives the fingers onto the higher bar or rim (the main failure), and its configuration-based hold set point leaves the pot bottom about 2.8 cm lower, near the 10 cm success line.

Run 62 ruled out a constant upward output bias as the approach fix. At strengths large enough to help the target (0.45-0.6), training arms start hovering and never descend (57-93% for robot0). The window is narrow and fragile.

Before designing a better approach fix, I need to settle how the descent endpoint is determined. In the model, I'll start training episodes with the arm physically 2.8 cm higher, and also 2.8 cm lower, than the home pose, then compare the absolute minimum height and the height at step 40. If the arm descends to the same absolute height regardless of start, the endpoint is position-regulated. That would contradict run 53, so I'd look for which input carries it. If it descends the same amount, the approach is feedforward, and a gated fix must shrink the descent program itself.

```python
def model_rollout_init(W, D, ep, T, dz):
    # start with arm physically shifted by dz (consistent q, cos, sin, eef, g)
    D2 = {k: D[k] for k in ('obs',)}
    o0 = D['obs'][ep,0].copy()
    o0 = shift_parts(o0[None], dz, ('q','eef','g'))[0]
    # recompute eef from FK for consistency
    for r in (0,1):
        p,_ = fk_full(o0[19+50*r:26+50*r][None], r); o0[54+50*r:57+50*r]=p[0]
    o0[13:16]=o0[7:10]-o0[54:57]; o0[16:19]=o0[10:13]-o0[104:107]
    fake = {'obs': np.concatenate([o0[None,None], D['obs'][ep:ep+1,1:]],1)}
    trj,_ = model_rollout(W, fake, 0, T=T)
    return trj
for dz in [0.0, 0.028, -0.028]:
    zmin0=[]; zmin1=[]; z40_0=[]; z40_1=[]; st0=[]; st1=[]
    for ep in range(20):
        trj = model_rollout_init(Wc, tr, ep, 61, dz)
        st0.append(trj[0,56]); st1.append(trj[0,106])
        zmin0.append(trj[:,56].min()); zmin1.append(trj[:,106].min()); z40_0.append(trj[40,56]); z40_1.append(trj[40,106])
    print(f'start dz {dz:+.3f}: r0 start {np.mean(st0):.3f} min {np.mean(zmin0):.3f} z40 {np.mean(z40_0):.3f} | r1 start {np.mean(st1):.3f} min {np.mean(zmin1):.3f} z40 {np.mean(z40_1):.3f}')
```