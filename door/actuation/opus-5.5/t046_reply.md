The swap test shows the stalled state differs from training mainly in arm posture, not in what the policy sees about the door.

- **Posture is far off.** At the same handle angle, joint positions differ by +0.36 (q0), +0.46 (q1), −0.27 (q2) and +0.33 (q5) rad. The end-effector position is within about 1 cm and its orientation differs by about 0.2 in quaternion components.
- **Only posture inputs move the decision.** Swapping joint positions brings a0 back to 0.93 and a1 to 0.02. Swapping eef_quat raises a1 to 0.48, and swapping joint velocities raises it to 0.03. The handle, hinge, end-effector-to-handle offset and gripper inputs barely matter (a1 stays at about −0.2).
- **Revised view.** The arm has drifted through its redundant range of joint configurations: q0 up and q2 down, with roughly the same hand position. That unfamiliar posture, not the gripper or the end-effector offset, is what stops the shoulder push.

The stalled window (t=400–500) has had hundreds of steps to drift further, so I need to see when the drift builds up. Next I will track the joint offsets from the matched training episode at the same handle angle through the turn (handle 0.3, 0.6, 0.9, 1.0), split by target success and failure, along with how long each spends between those angles. If failures drift more and earlier, before the latch, a slower turn under the weaker servo is letting posture error accumulate. That would point to restoring how strongly the policy's posture corrections act, not to a gripper or handle-reading fix.

```python
succ = [e for e in range(20) if S_tg[e]==1]
def q_at(O, e, h):
    t = first(O[e,:,13] > h); return t, O[e, t, 14:21], O[e, t, 52:56]
print('mean joint offset target - train(same ep, same handle angle); dt = steps target - train')
for h in [0.15, 0.3, 0.6, 0.9, 1.0]:
    for name, eps in [('succ', succ), ('fail', fails)]:
        dq = []; dts = []; dquat=[]
        for e in eps:
            t1, q1, qu1 = q_at(O_tg, e, h); t0, q0, qu0 = q_at(O_tr, e, h)
            if t1 < 0 or t0 < 0: continue
            dq.append(q1 - q0); dts.append(t1 - t0); dquat.append(np.abs(qu1-qu0).sum())
        dq = np.array(dq)
        print(f'hq>{h:4.2f} {name}: n={len(dq)} dq={dq.mean(0)} |dq|max-mean={np.abs(dq).max(1).mean():.2f} dt={np.mean(dts):5.1f} dquat={np.mean(dquat):.3f}')
# drift of each joint over the turn (0.3 -> 1.0) in each env
for name, O, eps in [('train', O_tr, [e for e in range(100) if S_tr[e]]), ('tg succ', O_tg, succ), ('tg fail', O_tg, fails)]:
    d = []
    for e in eps:
        ta = first(O[e,:,13]>0.3); tb = first(O[e,:,13]>1.0)
        if ta>=0 and tb>=0: d.append(O[e,tb,14:21]-O[e,ta,14:21])
    print(f'{name:8s} q(hq=1.0)-q(hq=0.3): {np.mean(d,0)}  sd {np.std(d,0)}')
```