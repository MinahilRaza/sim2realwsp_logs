HYPOTHESIS: The target gripper closes at a rate-limited ~0.0024 m/step of gap (~0.024 m/s per finger, a constant cap) instead of up to ~0.006 m/step in training. Closing from fully open onto the 5 cm carton therefore takes ~13+ steps instead of ~5. The policy moves the hand on its training-time schedule (and probably on cues from the gap value), so the hand moves away before the fingers make contact.

Run 7 shows target finger closure is a nearly constant 0.0022-0.0024 m/step regardless of command magnitude, which looks like a speed cap. In training, closure runs at up to 0.005-0.006 m/step and reaches the carton (gap 0.049) about 5 steps after a sustained close. In seed 9 target, the hand rose and drifted 1.6 cm from the carton (d 0.054→0.070) between steps 70 and 76, while the gap was still 0.063→0.050. In training the hand stayed at d = 0.054 while the fingers closed.

Next I'll look at the carton position in the gripper frame during the close in both environments, to see which hand motion makes the fingers miss: vertical rise, lateral drift, or rotation. I'll also look at the arm actions over those steps. If the target arm actions differ from training at the same gap values, that tells me which inputs the policy uses to decide to move away. Then I can test counterfactually whether feeding training-like gripper qpos/qvel changes those actions.

```python
def m2e(o, t):  # carton in gripper frame at step t (field is lagged, so take t+1)
    return o[t+1,0:3]
e=seeds.index(9)
print('step | TRAIN m2e(gripper frame) gap a[0:7] | TARGET m2e gap a[0:7]')
for t in range(60,84,2):
    print(t, np.round(m2e(tr['obs'][9],t),3), round(float(tr['obs'][9,t,60]-tr['obs'][9,t,61]),3), np.round(tr['actions'][9,t,:7],1), '|', np.round(m2e(obs_t[e],t),3), round(float(obs_t[e,t,60]-obs_t[e,t,61]),3), np.round(act_t[e,t,:7],1))
# where is the carton (gripper frame) at grasp onset in training (all episodes)
P = tr['phases']; g_on = tr['phase_first_step'][:,1]
M = np.array([tr['obs'][k,g_on[k]+1,0:3] for k in range(100) if g_on[k]>=0])
print('train gripper-frame carton offset at grasp onset: mean', M.mean(0).round(3), 'std', M.std(0).round(3), 'min', M.min(0).round(3), 'max', M.max(0).round(3))
```