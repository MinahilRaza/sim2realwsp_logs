HYPOTHESIS: the target gripper's finger actuator is weaker (lower force limit or stiffness), so finger 1 cannot shove the lever aside when the fingers open at the handle (target-specific wedge failures, q0max 0.024/0.032 vs ≥0.038 in all training episodes) and yields under the pull load; the fix must make the policy's grasp less dependent on finger force

The target-specific grasp failures are a mode absent from training: finger 1 is blocked below 0.035 when opening at the lever (eps 5, 14; marginal in 19, 2), whereas all 100 training episodes open fully (q0max 0.038–0.039) because the stronger finger pushes the lever away (handle rotates 0.03→0.13 rad during the shove). To learn whether the weakness is a force limit (gravity would then make the two fingers asymmetric: finger 1 opens upward, finger 2 downward with the gripper tilted 37°) or a stiffness change, I will compare both fingers' free-motion opening and closing speeds between environments under matched commands; this also tells me whether saturating the "close" command can add holding force (stiffness-limited) or not (force-limited).

```python
for e in [2,3,15,13]:
    o1,a1,o2,a2=tr['obs'][e],tr['actions'][e],tg['obs'][e],tg['actions'][e]
    t1=np.argmax((o1[:,60]>0.005)&(np.arange(500)>25)); t2=np.argmax((o2[:,60]>0.005)&(np.arange(500)>25))
    print(f'ep {e} OPENING  train dq0 {np.round(np.diff(o1[t1-1:t1+6,60]),4)} dq1 {np.round(np.diff(o1[t1-1:t1+6,61]),4)}')
    print(f'       target dq0 {np.round(np.diff(o2[t2-1:t2+6,60]),4)} dq1 {np.round(np.diff(o2[t2-1:t2+6,61]),4)}  cmds equal? {np.allclose(np.sign(a1[t1-3:t1+5,7]),np.sign(a2[t2-3:t2+5,7]))}')
# closing at the start (identical commands up to divergence): per-step dq for first 12 steps
e=0
print('closing t=0..12 train dq0', np.round(np.diff(tr['obs'][e][:13,60]),4)); print('closing       target dq0', np.round(np.diff(tg['obs'][e][:13,60]),4))
print('closing train dq1', np.round(np.diff(tr['obs'][e][:13,61]),4)); print('closing target dq1', np.round(np.diff(tg['obs'][e][:13,61]),4))
print('gripper z-axis world at t=5 (train):', np.round(quat_to_R(tr['obs'][0][5,52:56])[:,2],2), 'y-axis', np.round(quat_to_R(tr['obs'][0][5,52:56])[:,1],2))
print('gripper y-axis world at t=40:', np.round(quat_to_R(tr['obs'][0][40,52:56])[:,1],2))
```