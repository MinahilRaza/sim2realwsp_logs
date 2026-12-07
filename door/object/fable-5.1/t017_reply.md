HYPOTHESIS: the target handle's restoring spring makes the handle lag and the lever shift relative to the fingers; the policy's gripper command then drifts toward "close", the fingers close since the lever no longer blocks them, and because the policy uses finger opening as its "push the handle" phase cue, the elbow/wrist drive collapses, the hand slides off and the handle springs back.

The a[7] attribution again points to the fingers themselves (gripper_qpos, gripper_qvel) plus handle_to_eef_pos: once the fingers start closing, the policy commands more closing (self-reinforcing). But the finger dynamics are not yet clear: in training the fingers stay pinned at 0.04 through the turn although a7 is roughly symmetric, which suggests the lever itself blocks them or that the gripper target saturates. I will print the per-step a7 and finger position sequence for ep2 in both environments during steps 40-160 to pin down the gripper's response rule (increment proportional to a7? blocked by the lever?), which determines whether a fix on the a[7] output alone can keep the fingers open.

```python
e=2
print("t: train a7 / grip  ||  target a7 / grip")
for t in range(40,165,3):
    print(t, f"{a_tr[e,t,7]:+.2f} {o_tr[e,t,60]:.4f} {o_tr[e,t,62]:+.4f}  ||  {a_tg[e,t,7]:+.2f} {o_tg[e,t,60]:.4f} {o_tg[e,t,62]:+.4f}")
```