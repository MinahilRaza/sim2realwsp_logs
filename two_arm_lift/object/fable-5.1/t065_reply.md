HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

With v=40 mm/step the gate produces a clear net upward intent in the stall states (median +8.7 mm/step, 87% positive) while keeping the outward push (+21.9), and in training it is almost silent in successful episodes (6.8 gate-on steps per episode) and fires mainly in the episodes whose arm was stuck anyway. I save this as candidate 1 (copy in /work/best_1) and record the notes, then continue with robustness checks (time course of the gate in each target episode, counterfactual lifted-off states, and a quantified comparison with the alternative fixes: horizontal-servo scaling and an ungated +z bias).

```python
import shutil, os
for n in ['W0','b0','W1','b1','W2','b2']:
    save_edit(n, Wc1[n].astype(load_original(n).dtype))
print('edited:', edited())
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited','/work/best_1')
# sanity: forward pass with saved weights equals Wc1
Ws=current_weights(); print('max diff saved vs built:', max(np.abs(Ws[n]-Wc1[n]).max() for n in Ws))
with open('/work/notes.md','a') as f:
    f.write("""
## Key mechanism (runs 57-64)
- Policy strategy: push outward (toward own base) + down with saturated cmds until the BAR blocks the hand (servo field: outward cmd +4..+18 mm/step in all rel_out bins; no convergence; side drift). Close cmd turns + when rel_up>-1cm.
- Actual eef motion ~0.13-0.15 x intended. FK: Panda DH, base yaw +-90deg, grip site 0.095 beyond flange (1.5mm err). zdot from joint_vel via fixed Jz row (corr 0.98).
- Rejected: hover-until-aligned gate (policy overshoots bar; world-frame box fragile vs yaw/side offsets); constant +z bias (cancels final descent, policy down intent near bar only -6..-14).
## Candidate 1 (saved, /work/best_1), run 63-64
Gated 'fingertip clearance hop': repurposed layer0 units A0=7,B0=20,C0=230 (arm0), A1=88,B1=221,C1=118 (arm1), LU=124 (shared), layer1 gates G0=150 (arm0), G1=155 (arm1).
Gate ON iff -3.5cm<rel_up<-1cm AND zdot>-0.3mm/step (not descending) AND pot_z<0.90 (not lifted). Output: + J+ z-direction (D0/D1) scaled to v=40mm/step intended on that arm's joints (W2 col = Dv/2, b2 += Dv/2).
Removed units compensated by mean activation. K=400,Kv=200,Kp=300,G=3.
Checks: gate on in 82% of stall states; net up +8.7 median (87%>0), out +21.9 kept. Train: gate on 2.6% approach, 1.4% grasp, 0% hold; |da| gate-off 0.02-0.035; successful train eps avg 6.8 gate-on steps.
""")
```