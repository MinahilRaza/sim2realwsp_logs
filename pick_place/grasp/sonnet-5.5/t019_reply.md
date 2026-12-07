HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower. The policy's gripper behaviour is a timed or geometric schedule calibrated to fast fingers, so the fingers lag behind what the policy expects at the grasp (it lifts before contact) and at the release (carton freed ~10 steps late). The velocity-reading pathway contributes only a small part.

Run 18 shows that the gripper_qvel pathway is a weak brake on the arm.
- In training, replacing the pre-contact finger velocities with target-like ones (×0.4) changes the vertical command only from -1.17 to -0.80 mm/step.
- In the target, rescaling qvel by 2.5 changes it from -0.65 to -0.88 mm/step.

Reading velocity correctly is therefore not enough. The bigger factor is when the policy closes and lifts relative to how fast the fingers can follow. The 70% per-step flicker of the gripper command suggests the policy regulates the finger gap by feedback towards a desired gap that depends on how close the hand is to the carton. I'll test this: on recorded training states along the approach and grasp, I'll sweep the gap input (keeping qvel = 0) and find the gap g* at which the gripper command crosses zero. If g* falls smoothly from fully open to carton width as the hand closes in, the policy is a gap tracker. The slow target gripper then simply lags the falling set point, which suggests an "anticipation" fix: lead the set point in time.

```python
gap_grid=np.linspace(0.0,0.08,33)
def gstar(o):
    O=np.repeat(o[None],len(gap_grid),0); O[:,60]=gap_grid/2; O[:,61]=-gap_grid/2; O[:,62:64]=0
    a7=policy_act(W,O)[:,7]
    # largest gap at which a7<0 (open) above it and >0 below? report crossing
    s=np.sign(a7); idx=np.where(np.diff(s)!=0)[0]
    return gap_grid[idx[0]] if len(idx)==1 else (gap_grid[idx] if len(idx) else (0.08 if a7.mean()>0 else 0.0)), a7
for k in [9,3,7]:
    g=grasp_on[k]
    print('train seed',k,'grasp onset',g)
    for t in range(g-24,g+6,3):
        o=tr['obs'][k,t]; gs,a7=gstar(o); dz=o[51]-o[9]
        print(f'  t={t} d={np.linalg.norm(o[49:52]-o[7:10]):.3f} eefz-milkz={dz:.3f} gap={o[60]-o[61]:.3f} a7={tr["actions"][k,t,7]:+.2f} g*={gs}', 'a7(gap=0.08,0.05,0.03):', np.round(a7[[32,20,12]],2))
```