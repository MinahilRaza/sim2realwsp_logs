HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

WG4 (E1 + band gate with shoulder strength 4) gives the best surrogate result so far. In the target, P(no wedge, both arms) is 0.783 versus 0.618 for E1 alone and 0.612 for the original, and robot0's low-clearance fraction falls from 0.64 to 0.28. In training it is 0.843 versus 0.743. Hold commands equal E1's, and the gate-off j2 bias is ≤ 0.011. I'll save WG4 as the current edit, back it up to /work/best_2, and update the notes.

In the same run I'll estimate how much the E1 part actually raises the hold height. Using recorded target hold states, I'll measure how the policy's up command changes when the whole held system is perceived 5 mm higher, which gives the restoring slope of its height set point. The equilibrium gain is then roughly the E1 up-command increase divided by that slope. A gain of about 1 cm or more would make the marginal target holds (10.4-11.4 cm) safe.

```python
for k_ in ['W0','b0','W1','b1','W2','b2']:
    save_edit(k_, WG4[k_].astype(Wo[k_].dtype))
chk = current_weights(); print('max diff saved vs WG4:', max(float(np.max(np.abs(chk[k_] - WG4[k_]))) for k_ in WG4))
if os.path.exists('/work/best_2'): shutil.rmtree('/work/best_2')
shutil.copytree('/work/edited', '/work/best_2')
# hold set-point slope: perceive whole held system +5 mm higher
def lift_perception(dz):
    dq_ = {r: -DQV[r]*(dz/0.028) for r in (0,1)}
    A_, c_ = affine_raw(dq_, dz_robot=dz, dz_pot=dz); return A_, c_
Oh_tg_ = hold_states(Otg, tg); Oh_tr_ = hold_states(Otr, tr)
for nm_, Oh_ in [('TARGET', Oh_tg_), ('TRAIN', Oh_tr_)]:
    A5, c5 = lift_perception(0.005)
    u0 = up_cmd(WG4, Oh_); u5 = up_cmd(WG4, perceive_affine(Oh_, A5, c5))
    slope = (u5 - u0).mean(0)/5.0           # mm/step per mm of perceived lift
    du_E1 = up_cmd(WG4, Oh_).mean(0) - up_cmd(Wo, Oh_).mean(0)
    dz_eq = du_E1.mean() / (-slope.mean())
    print(f"{nm_}: slope (mm/step per mm) r0/r1 {np.round(slope,3)} | E1 up-cmd gain {np.round(du_E1,2)} | est. equilibrium rise {dz_eq:.1f} mm")
with open('/work/notes.md', 'a') as f_:
    f_.write("""
## Session 3 cont. (runs 99-107)
- Comparisons (surrogate TG P(no wedge both) / TR): orig 0.612/0.743; E1 only 0.618/0.784; gate only (no E1) 0.683/0.828; E1+gate k2=3 (WG2/WG3) 0.728-0.734/0.837-0.840; E1+gate k2=4 (WG4) 0.783/0.843.
- Gate sensitivity (ideal): rho .125-.135, zc .03-.04, zlo .008-.016 -> TG 0.70-0.75; k2 2/3/4 -> 0.67/0.74/0.80.
- k2 chosen by physics: at recorded target stall states k2=3 unloads (cmd up>0) 91%/100% (r0/r1); k2=4 100%/100% (r0 up +8.1 mm/step, out +19.5).
- E1b (r1 dq at hold pose) overshoots approach (-43mm) and no net hold gain -> rejected.
- WG3/WG4 use units L0U2=[88,35,198,101,7,129,116,223,124,224,17,78], L1U2=[150,71] (lowest max(approach,hold) mean-ablation effect).
- CURRENT EDIT = WG4 (saved run 108, backup /work/best_2). /work/best_1 = WG2 (k2=3, old units).
- NOTE: s_ (norm std) was clobbered in run 101 and restored in run 103 from NORM (verified exact).
""")
print('saved + notes')
```