HYPOTHESIS: The pot body is 1.2× larger so the handle loops/rim are 2.8 cm higher; the policy's approach descends on a profile that is insensitive to pot/handle/eef height inputs, so the fingers land on the loop and the arm stalls in contact; I still need to identify which inputs drive the descent.

The joint-space perception shift gave the opposite of what a position-tracking controller would do (perceiving the arm lower makes arm0 command more descent, arm1 is nearly insensitive), so the descent is not a joint-position feedback loop either; it must be driven by other inputs (joint velocity/acceleration, gripper opening state, quaternions, or a feed-forward "phase" encoded in several groups). I now do a group-wise ablation on the target approach states: replace each observation group by its normalised mean (zero in x) or by its t=0 value and measure the change of the intended vertical and outward motion for each arm. The group(s) whose removal changes the vertical command most are the ones to target; I expect the gripper-finger state (which opens during the first 10 steps and acts as a clock) and the velocity inputs to matter.

```python
groups={}
for nm,sl in OBS_FIELDS.items(): groups[nm]=sl
print(list(groups.keys()))
res=[]
for nm,sl in groups.items():
    O2=O.copy(); O2[:,sl]=mu[sl]  # normalised zero
    a2=policy_act(W,O2); i0=intended_batch(O,a2,0); i1=intended_batch(O,a2,1)
    res.append((nm, 1000*(i0[:,2]-base0[:,2]).mean(), 1000*(i1[:,2]-base1[:,2]).mean(), np.abs(a2-base_a).mean(), np.abs(a2[:,0:7]-base_a[:,0:7]).mean(), np.abs(a2[:,8:15]-base_a[:,8:15]).mean()))
res.sort(key=lambda r:-r[3])
print('group ablation (set to norm mean) on target approach states: dz arm0, dz arm1 [mm/step], |da| all, arm0 joints, arm1 joints')
for r in res: print(f'{r[0]:24s} {r[1]:+7.2f} {r[2]:+7.2f}   {r[3]:.3f} {r[4]:.3f} {r[5]:.3f}')
```