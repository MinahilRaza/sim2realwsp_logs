HYPOTHESIS: The target arm servo is delayed by 2 steps and about half as stiff, so the arm moves more slowly for the same commands. The policy reads joint velocity (and acceleration) as a cue that it is still moving and has not yet arrived, which keeps the gripper open. In the target it sees lower velocities, takes the hand to be arriving, and starts closing the gripper too early, while the delayed fast loops make the gripper and joints oscillate. The fingers then come down partly closed and misaligned on the carton.

The counterfactual is very informative, though not as I expected. Weakening the derivative inputs does not calm the gripper. Scaling joint_acc and joint_vel by 0.5 raises the share of far-approach steps with a closing command (a7 > 0) from 22% to 69% in training states (29% to 62% on target states). Neutralising gripper_qvel or joint_acc alone changes little. So the policy relies on the magnitude of joint velocity and acceleration to keep the gripper open while the arm is travelling. Attenuating these pathways is therefore the wrong fix, and the softer target arm, which produces smaller velocities and accelerations for the same commands, should itself push the policy toward premature closing. To test this I'll compare the hand speed and the joint-velocity and acceleration magnitudes, binned by distance to the carton during the approach, between training and target. I'll also compare the fraction of closing commands per distance bin. If the target is systematically slower at the same distance and closes more often far from the carton, the "slow means arrived" misreading is confirmed and rescaling the velocity reading becomes a principled candidate.

```python
def approach_profile(obs, act, pf, E):
    d = np.linalg.norm(obs[:E,:,7:10]-obs[:E,:,49:52], axis=-1)
    sp = np.r_['1', np.zeros((E,1)), np.linalg.norm(np.diff(obs[:E,:,49:52],axis=1),axis=-1)]*1000
    vn = np.linalg.norm(obs[:E,:,OBS_FIELDS['joint_vel']],axis=-1); an = np.linalg.norm(obs[:E,:,OBS_FIELDS['joint_acc']],axis=-1)
    bins = [0.05,0.08,0.12,0.16,0.20,0.25,0.35]
    rows=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        m = np.zeros(d.shape,bool)
        for e in range(E):
            g = pf[e,1] if pf[e,1]>=0 else 500
            m[e,10:g] = (d[e,10:g]>=lo)&(d[e,10:g]<hi)
        rows.append((lo,hi,m.sum(), sp[m].mean(), vn[m].mean(), an[m].mean(), (act[:E][m][:,7]>0).mean()))
    return rows
print('dist bin (m)   n   eef speed mm/step  |joint_vel|  |joint_acc|  frac a7>0')
for nm, o, a, pfx, E in [('TRAIN', obs_tr, act_tr, tr['phase_first_step'], 100), ('TARGET', obs_tg, act_tg, tg['phase_first_step'], 20)]:
    print(nm)
    for r in approach_profile(o, a, pfx, E): print(f'  {r[0]:.2f}-{r[1]:.2f}  {r[2]:5d}  {r[3]:6.2f}  {r[4]:7.3f}  {r[5]:7.3f}  {r[6]:.2f}')
```