HYPOTHESIS: the target cube is physically larger (half-size about 2.43 cm instead of about 2.07 cm). The policy's grasp and lift, learned for the smaller cube, then leave the cube centre only just above the 0.84 m success height, or lose it.

The resting half-size is 0.0238-0.0248 m in all 20 target episodes, against 0.0198-0.0217 m in training. In the cleanly held target episodes, half the finger width is 0.0247-0.0251 m, which agrees. During the lift the target eef and cube end up about 1 cm lower than in training, even though the cube sits higher at rest. I need to find out why the lift ends lower: the policy reading a shifted cube z, or payload sag. To separate these, I'll look at eef z, cube z and the arm action magnitude during the lift for clean episodes in both environments.

```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
good = [4,7,9,11,12,13,14,17,19]
ts = list(range(60,200,10))+[250,300,400,499]
print('t      ', ts)
for name,o,a in [('tr',o_tr,a_tr),('tg',o_tg,a_tg)]:
    print(name,'eef z   ', np.mean([o[e,ts,47] for e in good],0))
    print(name,'cube z  ', np.mean([o[e,ts,2] for e in good],0))
    print(name,'g2c z   ', np.mean([o[e,ts,9] for e in good],0))
    print(name,'|a_arm| ', np.mean([np.abs(a[e,ts,:7]).mean(1) for e in good],0))
    print(name,'a_grip  ', np.mean([a[e,ts,7] for e in good],0))
    print(name,'gq width', np.mean([(o[e,ts,56]-o[e,ts,57]) for e in good],0))
# per-joint mean action over steps 120-200 train vs target (clean episodes)
for name,a in [('tr',a_tr),('tg',a_tg)]:
    print(name,'mean joint action steps 110-200:', np.mean([a[e,110:200,:7].mean(0) for e in good],0))
for name,o in [('tr',o_tr),('tg',o_tg)]:
    print(name,'mean joint_pos steps 150-200:', np.mean([o[e,150:200,10:17].mean(0) for e in good],0))
```