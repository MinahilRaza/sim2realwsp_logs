HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's anticipatory close is effectively timed in absolute height for the training carton's top, and the network has no carton-height pathway, so it closes at or above the shorter carton's tapered top and the grasps pinch, miss or slip.

At the grasp, Fix A does what was intended. In the windows before the fatal high clamps, closing commands drop to 0 (seeds 1, 25, 35) or 2 (seeds 15, 37, where the recorded clamp sat inside the gate's transition at s = -0.007/-0.011). The successful low clamps (s ≈ -0.026 to -0.033) are untouched (g unchanged to ±0.02). The early air-closes of seeds 6, 9, 11 and 12 are removed. Holding is essentially untouched (12 flips in training grasp/lift/carry steps, all at the high-clamp edge). But the gate also flips 34% of all training steps from close to open, mostly after the carton is placed (the hand is above the placed carton, so s > 0) and at the start of the episode (335 flips in steps < 30). Those aren't needed for the fix and could change the arm's motion indirectly through the gripper-state inputs. To decide whether the gate must be confined to the pre-grasp approach, I'll test how much the arm actions depend on the gripper state. On recorded post-release states and early-episode states, I'll replace gripper_qpos/qvel with the values of a fully open, still gripper and measure arm-action change and intended hand motion. Large changes would mean the gate needs an extra condition, such as carton still in the start bin.

```python
def open_gripper(X):
    Xs = X.copy(); Xs[:,O['gripper_qpos']] = np.array([0.0399,-0.0399]); Xs[:,O['gripper_qvel']] = 0.0; return Xs
post=[]; early=[]
for e in range(100):
    p = tr['phases'][e,:,4]
    if p.any():
        tp = p.argmax(); post.append(otr[e,tp+5:tp+80])
    early.append(otr[e,3:30])
post=np.concatenate(post); early=np.concatenate(early)
for name,X in [('post-release',post),('early',early)]:
    a0,dp0 = intended(X, Worig); a1,dp1 = intended(open_gripper(X), Worig)
    fw = X[:,O['gripper_qpos']][:,0]-X[:,O['gripper_qpos']][:,1]
    closed = fw<0.06
    print(name,'n',len(X),'frac fingers<0.06:',closed.mean().round(2),
          '| arm |da| (closed-finger states) %.3f'%np.abs(a1-a0)[closed,:7].mean() if closed.any() else '',
          '| hand dp diff mm (closed) mean', np.round(1000*(dp1-dp0)[closed].mean(0),2) if closed.any() else '',
          '| |dp diff| mm', np.round(1000*np.abs(dp1-dp0)[closed].mean(0),2) if closed.any() else '')
```