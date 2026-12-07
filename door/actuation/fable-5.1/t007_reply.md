HYPOTHESIS: The 2-step actuation delay and lower controller gain make the policy's approach and grasp sloppier and the handle turn slower, so the arm drifts into joint configurations far outside the training distribution (joint 0/1/2 off by 2-3 normalised sigma) where the policy's learned mapping no longer commands the shoulder motion that turns the handle, and the latch (which releases at ~1.26 rad in training) never opens.

The stall-phase comparison shows that at the same handle angle (1.0-1.25 rad) the target arm is in a very different posture (joint_pos[0] 0.55 vs 0.21, joint_pos[1] 1.01 vs 0.61, joint_pos[2] −0.79 vs −0.54 rad, eef orientation shifted by 2-4 sigma) and nearly stationary, and the policy's output on joints 0/1 collapses (a[1] 0.11 vs 0.99). This means the failure is a closed-loop trajectory drift rather than a hard force limit. I will now trace how the posture drifts: plot joint angles, eef position relative to the handle, and handle angle vs time for a failing target episode and its matched training episode, to see whether the grasp point on the lever differs (slip) or whether the arm uses a different motion to turn the handle. This tells me which phase (reach/grasp/turn) the fix must address.

```python
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
e = 2
fig, axs = plt.subplots(4, 2, figsize=(14, 14))
for j in range(7):
    ax = axs[j//2, j%2]
    ax.plot(O_tr[e, :, 14+j], label='train'); ax.plot(O_tg[e, :, 14+j], label='target'); ax.set_title(f'joint {j}'); ax.legend()
ax = axs[3, 1]; ax.plot(O_tr[e, :, 13], label='handle tr'); ax.plot(O_tg[e, :, 13], label='handle tg'); ax.plot(O_tr[e, :, 6], '--', label='hinge tr'); ax.plot(O_tg[e, :, 6], '--', label='hinge tg'); ax.legend()
plt.tight_layout(); plt.savefig('/work/ep2_joints.png')
# handle_to_eef and eef pos relative to door during turn
for env, O in [('train', O_tr), ('target', O_tg)]:
    print(env)
    for t in [40, 60, 80, 100, 140, 200, 240, 300]:
        o = O[e, t]
        print(t, 'handle', o[13].round(3), 'h2eef', o[10:13].round(3), 'd2eef', o[7:10].round(3), 'eef', o[49:52].round(3), 'grip', o[60:62].round(3), 'handle_pos', o[3:6].round(3))
```