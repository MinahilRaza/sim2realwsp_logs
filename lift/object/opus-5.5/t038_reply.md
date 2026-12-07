HYPOTHESIS: The target cube is larger and much heavier. While carrying, its extra weight (≈0.069 lift units) and the input-reading effects of the bigger cube (net ≈0.031 lift deficit) make the policy's height feedback (gain ≈0.15/cm) sag ~0.9 cm, so the cube ends at 0.837-0.85 instead of ~0.86.

The gate is robust in carry. Under ±1 cm grasp offsets, 30-45° cube yaw, doubled joint velocities, 5 mm wider fingers or a 5 mm higher cube, the mean target-carry gate stays 0.89-0.99, with the 5th percentile ≥0.56 in the worst case (+1 cm lateral y offset). The approach set is a surprise: its mean gate is 0.017, but the 99th percentile is 0.965. So ~1-2% of "open gripper, cube on table" states have the gate fully on. The earlier audit (fingers open and within 5 cm) found only 0.26%, so these states must be elsewhere, perhaps later in failed episodes or during reopen/regrasp sequences. Next I will list which episodes and time steps have gate > 0.5 in that set, with the gripper command, finger separation, distance to the cube and eef height. If they are reopen moments right after a carry or a missed grasp (gate decaying, arm above the cube), the upward bias there is benign. If they are genuine first-approach states, I need a cleaner gate.

```python
Pr=Pft.copy(); G_tr=(H1t_r[:,:,125]+1)/2
idx=np.argwhere((Pr==0)&(G_tr>0.5))
print('n states gate>0.5 in approach-set:',len(idx),'of',(Pr==0).sum(),' episodes:',np.unique(idx[:,0]))
for e in np.unique(idx[:,0])[:12]:
    ts=idx[idx[:,0]==e,1]; o=tr['obs'][e]; a=tr['actions'][e]
    first_close=np.argmax(a[60:,7]>0)+60
    print(f'ep {e}: steps {ts.min()}-{ts.max()} (n={len(ts)}) first_close={first_close} succ={tr["success"][e]} | at {ts[0]}: sep {o[ts[0],56]-o[ts[0],57]:.3f} d {np.linalg.norm(o[ts[0],7:10]):.3f} eefz {o[ts[0],47]:.3f} cz {o[ts[0],2]:.3f} ga {a[ts[0],7]:+.2f}')
Gg=(H1g_r[:,:,125]+1)/2; idg=np.argwhere((Pfg==0)&(Gg>0.5)); print('target n',len(idg),'episodes',np.unique(idg[:,0]), [ (e, idg[idg[:,0]==e,1].min(), idg[idg[:,0]==e,1].max()) for e in np.unique(idg[:,0])])
```