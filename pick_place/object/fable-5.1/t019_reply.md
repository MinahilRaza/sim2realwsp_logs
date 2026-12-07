HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy's approach descends open-loop at a fixed rate (j2 and j4 saturated at +1, their tracking speeds nearly cancel vertically) and the close is triggered by horizontal alignment (joint-velocity/rel-xy ramp), so the grasp height is whatever the open-loop descent reaches at alignment — tuned to the 16 cm carton and ~2 cm too high for the shorter one.

The ablation shows the close ramp is driven by joint_vel (freeze → ramp stalls at −0.45) plus rel xy/z, i.e. by the deceleration of the horizontal approach (an alignment detector), not by height. Since j2 and j4 are deeply saturated (pre-clip 2.4-4.0) throughout the approach, the vertical descent rate is not under the policy's closed-loop control — which is why perception edits had no coherent effect. I now need the whole-episode structure of the pre-clip outputs and joint velocities (seed 1 train, every 5 steps) to see which output pathway could lower the approach/plunge without disrupting lift, carry and place, and I will check across the 47 training close events whether hand height at close is indeed a linear function of the close step (open-loop descent), which would validate "slower horizontal approach ⇒ lower grasp" as one lever.

```python
o = TR['obs'][1]; a = TR['actions'][1]
_,_,_,_,_,outall = policy_forward(W, o)
print('t   eefz  milkz  xyd   | pre j1    j2    j3    j4    j5    j6    j7   grip | vel j1    j2    j3    j4    j5    j6    j7 | fing')
for t in range(0, 200, 5):
    print(f'{t:3d} {o[t,51]:.3f} {o[t,9]:.3f} {np.linalg.norm(o[t,49:51]-o[t,7:9]):.3f} | ' + ' '.join(f'{v:5.2f}' for v in outall[t]) + ' | ' + ' '.join(f'{v:5.2f}' for v in o[t,35:42]) + f' | {o[t,60]:.3f}')
# relation between close step and height at close
print('\ncorrelation close step vs eef z at close (train):', np.corrcoef(rec_tr[:,1], rec_tr[:,4])[0,1])
slope = np.polyfit(rec_tr[:,1], rec_tr[:,4], 1); print('fit eefz = %.5f * step + %.3f  (mm/step: %.2f)' % (slope[0], slope[1], 1000*slope[0]))
```