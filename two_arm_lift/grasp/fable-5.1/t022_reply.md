HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so the lift starts before contact; amplifying the perceived robot0 finger velocity (k≈2-3) recalibrates the detector.

The opening-phase discrepancy grows mildly with k (robot0 arm 0.12 → 0.16 at k=2 → 0.24 at k=3, all below the natural across-episode spread of 0.275 and confined to steps 1-12), so the approach cost of k up to ~3 is modest. Before fixing k, I must check that the remaining failure type is covered: seed 73 (and 56) held the pot for 100+ steps with grasp0 off and then lost it, and its pre-contact lift sum was positive (+4.5), so the premature-lift mechanism may not explain it. I will trace seed 73 (steps 30-62) in both environments: finger position/velocity, eef height, handle offset, lift output, and the edited policy's output, to see whether the grasp was already off-centre at closure (e.g. the eef still descending/moving sideways while the slow fingers closed) and whether the edit would change the actions at that moment.

```python
s=73; j=list(seeds_tg).index(s); W2=edit_qvel(2.5)
print('seed 73: step | TRAIN q qvel eefz d0 dz a1 lp | TARGET q qvel eefz d0 dz(handle-eef z) a1 lp | a1,lp with k=2.5 on target obs | eef0 xy speed tr/tg')
for t in range(28, 64):
    o=tr['obs'][s]; ot=tg['obs'][j]
    a=act(W,o[t:t+1])[0]; at=act(W,ot[t:t+1])[0]; ak=act(W2,ot[t:t+1])[0]
    v=fld(o,'gripper0_to_handle0')[t]; vt=fld(ot,'gripper0_to_handle0')[t]
    sp=np.linalg.norm(fld(o,'robot0_eef_pos')[t+1,:2]-fld(o,'robot0_eef_pos')[t,:2]); spt=np.linalg.norm(fld(ot,'robot0_eef_pos')[t+1,:2]-fld(ot,'robot0_eef_pos')[t,:2])
    print(f"{t:3d} | {fld(o,'robot0_gripper_qpos')[t,0]:.4f} {fld(o,'robot0_gripper_qvel')[t,0]:7.4f} {fld(o,'robot0_eef_pos')[t,2]:.3f} {np.linalg.norm(v):.3f} {v[2]:6.3f} {a[1]:5.2f} {lift_proj(a[None])[0,0]:5.2f} | {fld(ot,'robot0_gripper_qpos')[t,0]:.4f} {fld(ot,'robot0_gripper_qvel')[t,0]:7.4f} {fld(ot,'robot0_eef_pos')[t,2]:.3f} {np.linalg.norm(vt):.3f} {vt[2]:6.3f} {at[1]:5.2f} {lift_proj(at[None])[0,0]:5.2f} | {ak[1]:5.2f} {lift_proj(ak[None])[0,0]:5.2f} | {sp:.4f} {spt:.4f}  g0flag {int(ph_tr[s][t,2])}/{int(ph_tg[j][t,2])}")
```