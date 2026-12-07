HYPOTHESIS: the gripper's holding force is lower in the target (weaker finger actuator) so finger 1 yields under the pull load—but the extra handle overshoot at first contact (target finger less displaced, handle more) hints instead at a less resistive handle joint, so I must check finger free-motion speed and the handle's free dynamics to decide

Arm tracking before the slip is identical in matched episodes and the post-slip coupling is rigid (2.24–2.30 rad/m ≈ training), so the door load is unchanged and the failure is in the finger's ability to hold. However, at the first finger–lever contact (t≈23, ep 0) the target finger is less displaced (0.0010 vs 0.0018) while the lever swings more, which fits a lever that resists less rather than a finger that yields more. I will compare finger velocities in free motion (opening at t≈33–45 with near-identical commands) between environments—a weaker actuator would move slower—and compare the handle's free response (overshoot and settling) at first contact across episodes, to decide between "weaker gripper" and "lower handle/latch resistance (or lower pad–handle friction)".

```python
# 1) free-motion finger speed when opening near handle: find in each matched pair the window where commands are negative and fingers free
for e in [0,2,3,6,13,15]:
    o1,a1,o2,a2=tr['obs'][e],tr['actions'][e],tg['obs'][e],tg['actions'][e]
    # first t after 25 where q0 rises above 0.005
    t1=np.argmax((o1[:,60]>0.005)&(np.arange(500)>25)); t2=np.argmax((o2[:,60]>0.005)&(np.arange(500)>25))
    print(f'ep {e}: train t={t1} q0 next 6: {np.round(o1[t1:t1+6,60],4)} cmds {np.round(a1[t1-2:t1+4,7],2)}')
    print(f'       target t={t2} q0 next 6: {np.round(o2[t2:t2+6,60],4)} cmds {np.round(a2[t2-2:t2+4,7],2)}')
# 2) first contact handle response, all 20 eps: max |handle| before t=40 and finger q0 at that time
print('first-contact handle deflection: ep, train max|h| (t), target max|h| (t), q0 tr/tg at that t')
for e in range(20):
    o1,o2=tr['obs'][e],tg['obs'][e]
    h1=o1[:40,13]; h2=o2[:40,13]; i1=np.argmax(np.abs(h1)); i2=np.argmax(np.abs(h2))
    print(e, f'{h1[i1]:+.3f} ({i1})', f'{h2[i2]:+.3f} ({i2})', f'{o1[i1,60]:.4f} {o2[i2,60]:.4f}', 'dist', f'{np.linalg.norm(o1[i1,10:13]):.3f}')
```