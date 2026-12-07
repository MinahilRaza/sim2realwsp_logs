HYPOTHESIS: the policy's gripper regulator reads only finger 2 (confirmed causally: swapping finger readings shifts a7 by +0.3…+0.5, swapping the other way changes nothing), so when the lever is forced against finger 1 in the target it does not clamp; additionally some target failures occur in the turn phase with both fingers fully open (hand sliding down the lever), a mode I must characterise before choosing the edit.

The finger-reading asymmetry is now established causally, and symmetrising the reading ("read the mean finger instead of finger 2") would leave free-motion behaviour unchanged (fingers symmetric) while making the policy clamp when finger 1 is pushed open. Before computing the edit I check the second failure mode: whether training failures (eps 9, 11, …) show the same turn-phase pattern as target eps 5/14 (fingers fully open, hand stalled or sliding down the lever) — i.e. whether the target just makes an existing failure mode more frequent — by printing finger openings, lateral offset, dz, handle angle and gripper command for the six training failures during their turn phase.

```python
fail_tr=np.where(tr['success']==0)[0]; print("train failures:",fail_tr)
for e in fail_tr:
    O=tr['obs'][e]; A=tr['actions'][e]
    d=np.linalg.norm(O[:,10:13],axis=1); hq=O[:,13]; hz=O[:,6]
    print(f"--- train ep {e}: hq max {np.abs(hq).max():.2f} hz max {hz.max():.3f} dmin {d.min():.3f} | at t=80..300 step 40:")
    for t in range(80,301,40):
        R=Rot.from_quat(O[t,52:56]).as_matrix(); lat=R[:,1]@O[t,10:13]
        print(f"   t={t:3d} hq {hq[t]:.2f} hz {hz[t]:.3f} d {d[t]:.3f} lat {lat:+.3f} dz {O[t,12]:+.3f} f1 {O[t,60]:.3f} f2 {-O[t,61]:.3f} a7 {A[t,7]:+.2f} |a| {np.abs(A[t,:7]).mean():.2f}")
```