HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

WG5 (WG4 plus the shared "pot resting on the table" condition) behaves as designed:
- **Lifted states:** the built gate is now off in essentially all of them (0.0000 target, 0.0001 training, versus 6% of robot0's lifted training steps before).
- **Fidelity:** agreement with the ideal gate is unchanged (0.979/0.996).
- **Approach surrogate:** P(no wedge, both arms) is 0.791 in the target and 0.844 in training, equal to or slightly better than WG4.
- **Hold surrogate:** training holds settle 1.8 cm above the original's. Target holds gain +0.6 to +1.5 cm relative to the original over the first 3 s; the free-space model decays later in both E1 variants, so that number is less certain.

WG5 is cleaner than WG4 because the override now acts only in the situation it is meant for, so it becomes the submitted edit. I'll save it, back it up to /work/best_3, and record the comparison in the notes. Afterwards I'll run a final consistency check of the saved tensors against WG5.

```python
for k_ in ['W0','b0','W1','b1','W2','b2']:
    save_edit(k_, WG5[k_].astype(Wo[k_].dtype))
chk = current_weights(); print('max diff saved vs WG5:', max(float(np.max(np.abs(chk[k_] - WG5[k_]))) for k_ in WG5))
print({k_: (chk[k_].shape, chk[k_].dtype) for k_ in chk})
if os.path.exists('/work/best_3'): shutil.rmtree('/work/best_3')
shutil.copytree('/work/edited', '/work/best_3')
with open('/work/notes.md', 'a') as f_:
    f_.write("""
## Session 3 cont. (runs 108-115)
- Hold surrogate (load-balanced: recorded hold action = load offset, pot carried rigidly, 100 steps):
  TRAIN (612 starts): orig -0.09cm, E1 +2.28, WG4 +1.90, WG5 +1.79 (stable). TARGET (61 starts): orig -0.54, E1 +0.27 (peak +0.9 @t30-60), WG4 +0.29, WG5 +0.09 (peak +0.94 @t30).
  Policy hold height feedback is weak (d up-cmd / d perceived lift = -0.05/-0.20 mm/step per mm).
- Uncovered stalls (gate off) lie at rh 13.2-14.3cm (seed 8 r0, seed 3 r1), overlapping side-bar grasps (rh ~13.3-14) -> rho kept 0.13.
- Gate fired in 6% of TRAIN r0 lifted steps -> added shared 'pot resting' unit (pot_z < 0.91) -> WG5.
- WG5 = E1 + band gate (k2=4, k4=.5, rho .13, band 1.2-3.5cm, pot_z<.91), 13 layer-0 units L0U3=[88,35,198,101,7,129,116,223,124,224,17,78,20], 2 layer-1 units [150,71].
  built-vs-ideal corr .979/.996; gate off in lifted steps; surrogate TG P(no wedge both) 0.791 (orig .612), TR .844 (orig .743).
- CURRENT EDIT = WG5 (saved run 115, backup /work/best_3).
""")
print('saved WG5 + notes')
```