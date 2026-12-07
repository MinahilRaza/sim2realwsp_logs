HYPOTHESIS: The target cube is about 3× heavier. The policy's lift/hold commands carry payload compensation sized for the light cube, so first lift attempts fail far more often (0/100 training episodes never lift vs 3/20 target: stall in ep 6, cube rotating out in ep 15, stuck pressing a tilted cube in ep 16). When the cube is lost, the policy often deadlocks with a closed, empty gripper.

The drop analysis sharpens the picture. Later drops are equally common (10/100 training, 2/20 target, and both target drops recovered). What is new in the target is failure of the first lift, which never happens in 100 training episodes. Fix A attacks the stall mechanism directly by supplying the missing payload compensation as soon as the gripper is closed. It does not change the ep-15 mechanism (an edge grasp in which the heavy cube rotates out, with a7 already positive so grip is maximal). Those cases can only be saved by recovery, and recovery fails in the same closed-empty deadlock that causes 5 of 9 training failures. I will now save Fix A as the current candidate (verified offline in run 31), back it up, and record findings in /work/notes.md. Then I will study the closed-empty deadlock in the network, to see whether a justified edit can make the policy reopen when its fingers have closed on nothing.

```python
for k in ['W2','b2']:
    save_edit(k, WA[k])
print('edited:', edited())
import shutil, os
os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f), '/work/best_1/')
notes = """# NOTES (Lift, Panda) — policy repair
## Diagnosis (runs 1-33)
- Actions recorded == policy output in both envs (run 3). Free-arm joint dynamics identical (run 6). Obs identities hold (run 10). => change is physical, object-related.
- Early (t<12) divergences are float/solver noise (~1e-5) amplified chaotically.
- Held-phase: target policy outputs extra sustained lift: j1 -0.046, j3 +0.027, j5 +0.022 (median of 14 matched pairs) = commanded Cartesian +1.75 fwd, +1.70 up (mm/step, J fit R2 .98).
  Matched ratio of vertical hold command target/train median 2.93 (16 pairs) => CUBE ~3x HEAVIER (payload not in grav-comp).
- Cube creeps lower in grip faster (5.6 vs 1.9 mm/400 steps), final cz 0.858 vs 0.8635; 2/17 target successes end <0.845.
- Policy hold loop regulates gripper height (d uz/d ez strong), cube z + g2c pathways cancel (blind to slip) (run 16). ez = 0.41*offset+0.864 (partial).
- Never-lifted episodes: train 0/100, target 3/20 (ep6 stall at cz .824 with lift units half on; ep15 edge grasp, cube rotated out, then closed-empty deadlock; ep16 stuck pressing tilted cube).
- Gripper: finger target integrates sign(a7) with step ~0.2 (R2 .975) -> grip force saturates if a7>0; grip firmness NOT a lever (creep uncorrelated with a7<0 frac).
- Training failures 9/100: all lifted then lost cube; 5/9 end in closed-EMPTY deadlock (w~0.001, hovering ez~.87, d~.05).
- Units: h1[191] = 'gripper closed' (-1 reach, +0.98 closed); h1[125]/h1[64] holding; h1[218] lifted (cz>.84).
## Fix A (saved, /work/best_1): payload feed-forward gated by h1[191]
- W2[:,191] += dff/2 ; b2 += dff/2, dff = [0,-0.0464,0,0.0266,0,0.022,0,0] (j1,j3,j5 pitch joints).
- Offline (run 31): held duz +1.63..1.65 of ideal 1.70 mm/step; reach far +0.2..0.36; a7 unchanged.
"""
open('/work/notes.md','w').write(notes); print('notes saved')
```