HYPOTHESIS: the main target failure is a fingertip collision with the cube top, which causes premature closing. Scaling the g2c y reading also raises a_grip, because the policy's closing logic reads the g2c y input, so a simple input amplification trades one failure for another.

Run 33 settles that: at 3-4 cm above the cube, P(a_grip > 0) rises from 0.12 (orig) to 0.27-0.39 for m = 2-3 on the recorded target states, and from 0.02 to 0.12-0.33 on training states. Even with the cube-height correction it stays too high. Amplifying the y reading therefore cannot be used as-is. Before deciding on an alternative, I want to know what makes the policy close right after the stall. I'll take the stalled target states (eps 2, 6, 16, 18, the 6 steps after the stall begins) and replace, one group at a time, the joint velocity, joint acceleration, eef pose, joint pose and gripper inputs by the same episode's pre-stall values. Then I'll see which group's removal brings a_grip back down.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
stall_t = {2:78, 6:81, 16:78, 18:76}
groups = {'cube_pos+quat (0:7)':slice(0,7), 'g2c (7:10)':slice(7,10), 'joint_pos+cos+sin (10:31)':slice(10,31),
          'joint_vel (31:38)':slice(31,38), 'joint_acc (38:45)':slice(38,45), 'eef_pos (45:48)':slice(45,48),
          'eef_quat (48:56)':slice(48,56), 'gripper (56:60)':slice(56,60)}
print('a_grip at stall states (t_stall .. +5) orig, and with each input group replaced by its value 6 steps earlier (pre-stall motion)')
tot={k:[] for k in groups}; base_all=[]
for e,ts in stall_t.items():
    for t in range(ts+1, ts+7):
        o1=o_tg[e,t].copy(); b=policy_act(Wo,o1[None])[0,7]; base_all.append(b)
        for k,sl in groups.items():
            o2=o1.copy(); o2[sl]=o_tg[e,ts-6,sl]
            tot[k].append(policy_act(Wo,o2[None])[0,7]-b)
print('mean a_grip at stall states: %.3f'%np.mean(base_all))
for k in groups: print('%-28s mean d a_grip when replaced: %+.3f'%(k, np.mean(tot[k])))
# what do vel/acc look like at the stall vs pre-stall
for e,ts in stall_t.items():
    print(e,'|qd| pre %.3f -> stall %.3f ; |qacc| pre %.2f -> stall(t..t+3) %.2f'%(np.abs(o_tg[e,ts-6,31:38]).mean(), np.abs(o_tg[e,ts+2:ts+6,31:38]).mean(), np.abs(o_tg[e,ts-6,38:45]).mean(), np.abs(o_tg[e,ts:ts+4,38:45]).mean()))
# and: is the stall-time closing present when the same inputs are fed but velocities set to typical descent values? (zero-stall check via all vel & acc)
dd=[]
for e,ts in stall_t.items():
    for t in range(ts+1,ts+7):
        o1=o_tg[e,t].copy(); b=policy_act(Wo,o1[None])[0,7]; o2=o1.copy(); o2[31:45]=o_tg[e,ts-6,31:45]; dd.append(policy_act(Wo,o2[None])[0,7]-b)
print('vel+acc together replaced: %+.3f'%np.mean(dd))
```