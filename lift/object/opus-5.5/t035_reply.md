HYPOTHESIS: The target cube is larger and much heavier. While carrying, its extra weight (≈0.069 lift units) and the wider finger reading of the bigger cube (≈0.045 lift deficit) make the policy's height feedback (gain ≈0.15/cm) sag ~0.9 cm, so the cube ends at 0.837-0.85 instead of ~0.86.

The gate timing is right. Unit 125 crosses 0.5 a median of 5 steps before lift-off (p10 2-3 steps), during finger closing, and is at ~0.8-0.9 when the cube leaves the table in both environments. So the anticipatory push coincides with the arm taking the cube's weight. I will now save the measured-weight version E1 (×1) as a first safe candidate and copy it to /work/best_1. Then I will write the notes file with the findings so far. In the same run I will evaluate a third, structurally different alternative, E-rescale: amplify unit 125's existing learned output column by the factor that gives the same carry lift, with b2 compensating so the approach is unchanged. This tells whether simply strengthening the network's own anticipation vector is as clean as the measured-load direction. I expect E-rescale to show larger lateral/wrist changes (its column has joint-0 and joint-4 components), which would favour the load-direction design.

```python
import shutil, os, json
for k in NAMES: drop_edit(k) if k in edited() else None
WE1=make_E1(dA)
save_edit('W2',WE1['W2']); save_edit('b2',WE1['b2'])
print('edited:',edited())
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited','/work/best_1')
# E-rescale alternative: W2[:7,125]*= (1+c), b2 += c*W2orig[:7,125] (so contribution unchanged at h=-1)
col=W0o['W2'][0:7,125]; c=(dA@Jz)/(2*(col@Jz)); print('rescale factor 1+c = %.3f'%(1+c))
WR={k:v.copy() for k,v in W0o.items()}; WR['W2'][0:7,125]*=(1+c); WR['b2'][0:7]+=c*col
print('added vector at h=+1 (rescale):',(2*c*col).round(3),' lift',(2*c*col)@Jz,' vs E1 dA',dA.round(3))
per=phase_eval(WR,'rescale'); print(per[['env','phase','mean_abs_arm','dlift']].round(4).to_string(index=False))
print('pred rise rescale target %.2f cm'%(predicted_rise(WR,Og2)*100))
notes="""# Notes (task: repair Lift policy for TARGET env)
## Findings
- Target cube is LARGER: half-size 2.40-2.50 cm (train 2.00-2.20; same seed -> monotone map), from spawn z = 0.81+half. Resting cube z +3.5 mm.
- Target cube is HEAVIER: free-arm dynamics identical (residual 0), but with cube in hand eef sinks extra 9.7e-5 m/step; coupled joint model -> extra load = action offset dA=[0,-0.093,-0.006,0.048,0,0.046,-0.002] (lift-equiv Jz.dA=0.069, per-episode 0.063-0.075, bootstrap tight). Size alone would predict ~18x smaller effect -> denser cube.
- Policy holds height with proportional feedback (consistent raise counterfactual: lift drive drops ~0.15/cm). Target carry sits ~0.9 cm lower (cube 0.851 vs 0.863); final z 0.837-0.861; failures ep10, ep15 at 0.837. Policy lift drive in target carry 0.088 vs 0.020 train (diff 0.068 = load).
- Attribution of carry lift deficit: gripper_qpos (fingers ~6.8mm/finger wider) +0.045; positions/joints (the sag) ; weight 0.069.
- Approach collisions (open fingers hit cube top, contact -> early close): 10/100 train, 4/20 target (eps 2,6,16,18; ep2 fails). Pre-existing weakness, mildly amplified. Not addressed.
- Gripper control is sign-based (finger traj identical for a7=-1 and -0.33). Grip wavering same in both envs; slip slightly larger target (-0.65 vs -0.44 mm/100 steps).
- h1 unit 125 = grasp-mode unit: ~-1 in approach (p95 gate<0.02), +1 carry, switches on ~5 steps before lift-off, off when gripper reopens; insensitive to finger reading.
## Edits
- E1 (saved, /work/best_1): W2[0:7,125]+=dA/2, b2[0:7]+=dA/2 (anticipatory extra-weight term gated by grasp mode). Approach |da|<=0.0005; carry +0.067 lift; predicted carry rise 0.44 cm (both envs) -> target 19/20 by final z.
- Alt C (input recalib of perceived height -1.5cm via b0): similar carry lift but approach |da| 0.03-0.04 and gripper cmd -0.08 -> rejected.
- Alt E1+finger (network's own finger-size response): lateral/wrist components -> rejected.
"""
open('/work/notes.md','w').write(notes); print('notes written')
```