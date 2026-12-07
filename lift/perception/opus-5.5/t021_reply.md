HYPOTHESIS: The target's only change is a corrupted cube-position observation: a constant bias of (+0.0100, 0, 0) m plus white noise (σ ≈ 3 mm). The bias shifts grasps toward the cube's −x edge, which causes the extra failures. Fix A cancels it exactly at the input.

The three-way comparison on bias-corrupted training states (residual commanded eef-x shift in mm/step and residual |Δa|, by phase approach / grasp / lift) separates the fixes clearly.
- A (input b0) is exact: dx residuals of −0.03 / −0.06 / −0.06 and |Δa| ≈ 0.001.
- B (b1, compensated via linearised propagation) is good but approximate: dx −0.31 / −0.13 / −0.28, |Δa| 0.007–0.009.
- C (b2 compensation at the output) leaves large state-dependent residuals, especially when lifting: dx −1.20, |Δa| 0.033, and gripper residual 0.030.

The physical cause sits at the input, so correcting it there is both exact and state-independent; this confirms A. All three fixes cost about the same in the training environment, roughly a −3.2 mm/step x-shift, because the training env has no bias. Next I'll check A on all recorded situations:
- the per-phase action change on the 20 real target episodes;
- the change on the 100 training rollouts;
- a prediction of the training-env impact, using the empirical success-by-offset relation and the observed closed-loop transfer (+1 cm bias → −0.64 cm median grasp shift) to count training episodes that would move into the +x edge zone.

I expect the target action changes to concentrate in the approach and grasp phases, and only a few training episodes to approach the +x edge.

```python
def phases_for(D, n):
    o=D['obs']; iss=D['is_success'][:n].astype(bool); bx = 0.0100 if D is tg else 0.0
    dist=np.linalg.norm(o[:n,:,g2c]-np.array([bx,0,0]),axis=2); ph=np.zeros((n,500),int)
    for e in range(n):
        reach=np.argmax(dist[e]<0.02) if (dist[e]<0.02).any() else 500
        fl=np.argmax(iss[e]) if iss[e].any() else 500
        ph[e,reach:fl]=1; ph[e,fl:]=3; ph[e][iss[e]]=2
    return ph
ph_tg = phases_for(tg,20)
A_tgA = act(W_A, o_tg)
for nm,k in [('approach',0),('grasp',1),('lifted',2),('post-drop/not lifted',3)]:
    m=ph_tg==k
    if m.sum()==0: continue
    d=(A_tgA-A_tg)[m]
    print(f'target {nm:22s} n={m.sum():5d} mean|da| arm {np.abs(d[:,:7]).mean():.3f} mean da7 {d[:,7].mean():+.3f} cmd eef dx change {eef_cmd(A_tgA[m])[:,0].mean()*1000-eef_cmd(A_tg[m])[:,0].mean()*1000:+.2f} mm')
A_trA = act(W_A, tr['obs'])
for nm,k in [('approach',0),('grasp',1),('lifted',2),('post',3)]:
    m=phase==k; d=(A_trA-A_clean)[m]
    print(f'train  {nm:22s} n={m.sum():5d} mean|da| arm {np.abs(d[:,:7]).mean():.3f} mean da7 {d[:,7].mean():+.3f}')
# predicted training-env grasp offsets under Fix A: shift +0.0064 (observed closed-loop transfer, mirrored)
off_tr = ftr.off_x.values; shifted = off_tr + 0.0064
print('train offsets >+0.0136 (would pass +2cm):', (off_tr>0.0136).sum(), '/100; max train offset', off_tr.max().round(4))
print('fraction of shifted train offsets in |off|>0.02:', (np.abs(shifted)>0.02).mean(), ' original:', (np.abs(off_tr)>0.02).mean())
```