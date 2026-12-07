HYPOTHESIS: The target handle resists turning and its reaction pushes the eef off the lever; the policy's push is additionally gated by a spurious finger-opening cue, so as the fingers close in the target the push drops, which speeds the slide-off and stall below the latch-release angle.

The a7 pathway is diffuse (|W2[7,u]| ≤ 0.1), with a pre-clip a7 mean of −0.11 (train) vs +0.08 (target) in the near-handle phase, and the target fingers drift closed because the gripper integrates the sign of a7 (a +0.1 bias closes them within ~5 s). There are strongly phase-selective h1 units (e.g. 56, 114, 51, 21: ≈−1 during the approach, +0.5…+0.8 near the handle in both envs), which can carry a near-phase "keep open" command without touching the approach. Before designing it, I need the timing of the natural finger opening in training (at what distance/time a7 goes negative and the fingers open) and the per-window distribution of the pre-clip a7 in both envs, to size the shift needed for the fingers to stay open near the handle while not delaying the pre-contact opening.

```python
pre7_tr=(H1tr@w7+W['b2'][7]); pre7_tg=(H1tg@w7+W['b2'][7])
D_tr=np.linalg.norm(Otr[...,10:13],axis=-1); D_tg=np.linalg.norm(Otg[...,10:13],axis=-1)
print('train: by distance bin -> mean a7 pre, p(a7>0), mean grip, and mean h1 of units 56,114,51,21,186')
bins=[(0.3,0.15),(0.15,0.1),(0.1,0.08),(0.08,0.06),(0.06,0.045),(0.045,0.03),(0.03,0.0)]
for hi,lo in bins:
    m=(D_tr<hi)&(D_tr>=lo)&(Otr[...,6]<0.3)&(Otr[...,13]<1.3); mg=(D_tg<hi)&(D_tg>=lo)&(Otg[...,6]<0.3)&(Otg[...,13]<1.3)
    print(f'd in [{lo:.3f},{hi:.3f}) TR n={m.sum():5d} a7pre {pre7_tr[m].mean():+.2f} p+ {(pre7_tr[m]>0).mean():.2f} grip {Otr[m][:,60].mean():.3f} h1 {H1tr[m][:,[56,114,51,21,186]].mean(0).round(2)} | TG n={mg.sum():5d} a7pre {pre7_tg[mg].mean():+.2f} p+ {(pre7_tg[mg]>0).mean():.2f} grip {Otg[mg][:,60].mean():.3f} h1 {H1tg[mg][:,[56,114,51,21,186]].mean(0).round(2)}')
# when does the gripper open in training: time & distance when grip first exceeds 0.03 after t=20
tt=[int(np.argmax(Otr[e,20:,60]>0.03))+20 for e in range(100)]; dd=[D_tr[e,t] for e,t in zip(range(100),tt)]
print('train: fingers reach 0.03 at t median %d (range %d-%d), distance median %.3f (10-90%%: %.3f-%.3f)'%(np.median(tt),min(tt),max(tt),np.median(dd),np.percentile(dd,10),np.percentile(dd,90)))
tt2=[int(np.argmax(Otg[e,20:,60]>0.03))+20 for e in range(20)]; print('target: fingers reach 0.03 at t', tt2)
```