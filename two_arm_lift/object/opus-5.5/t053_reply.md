HYPOTHESIS: The target pot is ~20% larger (wall/rim 1.4 cm further out, 2.8 cm higher). The policy's training absolute approach path reaches rim height ~3 cm too far inward, so the inner finger jams on the rim and never closes, and its absolute hold set-point leaves the bottom marginal. Translating each robot's perceived state by −Δ_r should make the target scene look like training: identical local handle/rim geometry, and the perceived pot bottom equal to the real one.

The surrogate now tracks training closed-loop to 0.5-0.7 cm median at t≤20. Target diverges only after t≈15-20, when the unmodelled rim contact occurs, so it is usable for free-space approach comparisons. Before implementing anything in the weights, I will test the concept with an ideal observation transform inside the surrogate, using an exact IK-based joint shift, on target-geometry initial states for all 100 seeds. For that I need two things now:
- (1) a validated synthesis of target initial observations from training ones: pot z +0.014, handle offsets scaled 0.169/0.155 horizontally and 0.074 vertically;
- (2) the finger axis, to define a rim-collision metric.

I expect the finger closing axis to align with the pot's out direction at grasp.

```python
KXY = 0.169/0.155
def to_target_geom(O):
    O = O.copy(); p = O[:, 0:3].copy(); p[:, 2] += 0.014; O[:, 0:3] = p
    for r in (0,1):
        h = O[:, sl('handle%d_xpos'%r)]; d = h - (p - np.array([0,0,0.014]))
        hn = np.concatenate([p[:, :2] + d[:, :2]*KXY, p[:, 2:3] + 0.074], 1)
        O[:, sl('handle%d_xpos'%r)] = hn
        O[:, sl('gripper%d_to_handle%d'%(r,r))] = hn - O[:, cs[r][3]]
    return O
syn = to_target_geom(Otr[mtr, 0])
print("synth vs recorded target t=0: max abs diff per field",
      {k: np.abs(syn[:, v]-Otg[:, 0, v]).max().round(4) for k, v in F.items() if np.abs(syn[:, v]-Otg[:, 0, v]).max() > 1e-4})
# finger axis: which FK axis aligns with pot out-direction at grasp
for r in (0,1):
    gf = tr['phase_first_step'][:, 2+r]; ee = np.where(gf >= 0)[0]
    O = np.stack([Otr[e, gf[e]] for e in ee]); Rm = fk(O[:, cs[r][0]], r)[1]
    ax = potaxes(O, r)
    for k, nm in enumerate('xyz'):
        comp = np.einsum('nai,ni->na', ax, Rm[:, :, k])
        print(f"robot{r} FK axis {nm} in (out,lat,up): median", np.round(np.median(comp,0),2), " |out| median", np.round(np.median(np.abs(comp[:,0])),2))
```