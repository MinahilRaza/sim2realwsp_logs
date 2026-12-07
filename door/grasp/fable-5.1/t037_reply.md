HYPOTHESIS: the weak target gripper cannot shove the handle shaft aside when the door-side finger (finger 1) meets it while opening; this "finger-1 blocked" state (finger 2 open, finger 1 stuck) occurs in 6/20 target episodes (2–3% in training) and resolves only by chance, so grasp wedges are the main target-specific failure, with pinch slips during pulls a secondary loss

Finger-1 blocking (q0+q1 < −0.008) occurs in target episodes 5, 6, 7, 9, 14, 16 (30%) but only in 6/100 training episodes (two of which failed), confirming the weak finger turns a rare training glitch into a common target failure. To learn how the block resolves when it does (eps 6, 7, 9, 16), I will trace the gripper-frame handle offset, finger positions, gripper command and handle angle through the blocked interval and its release in target ep 7 and ep 16; the release mechanism (hand moving along the finger axis, lever rotating, or command pattern) is what a fix should promote.

```python
def trace_block(o,a,t0,t1,step=4):
    print('  t | q0 q1 | a7 | handle-offset gripper (x,y,z) | handle angle | eef (x,y,z) | arm a[0:7]')
    for t in range(t0,t1,step):
        R=quat_to_R(o[t,52:56]); loc=R.T@o[t,10:13]
        print(f'{t:3d} | {o[t,60]:.4f} {o[t,61]:+.4f} | {a[t,7]:+.2f} | {np.round(loc,4)} | {o[t,13]:+.3f} | {np.round(o[t,49:52],3)} | {np.round(a[t,:7],1)}')
print('TARGET ep 7'); trace_block(tg['obs'][7],tg['actions'][7],36,112,4)
print('TARGET ep 16'); trace_block(tg['obs'][16],tg['actions'][16],36,66,3)
```