HYPOTHESIS: The target cube is roughly 3× heavier. It slides down in the fingers over the hold, which the policy's gripper-height loop does not register. Final cube heights therefore approach the 0.84 m threshold, and marginal grasps (high/off-centre) stall or drop.

Step-to-step action chatter is the same in both environments (mean |Δa| ≈ 0.7 per step on most joints in training and target), so it is a property of the policy, not a symptom of the change. Averages over windows remain the right way to read its intent. The key question for choosing a fix is whether the cube's position in the grip drifts continuously during the 25 s hold (creep, which grows with episode length) or drops once at lift-off. I will compute, per lifted episode, the grip offset (eef z − cube z) and the cube height shortly after lift and at several later times, in both environments. Steady growth of the offset in the target but not in training means creep, and the fix must make the policy keep the cube itself high. A one-time drop at lift-off would mean the grasp/lift phase matters more.

```python
def offs(O,i):
    cz=O[i,:,2]; up=np.where(cz>0.84)[0]
    if len(up)==0: return None
    t0=up[0]; tt=[t0+20, t0+100, t0+200, 499]
    tt=[min(t,499) for t in tt]
    return t0, [(O[i,t,47]-cz[t]) for t in tt], [cz[t] for t in tt]
print(' i  | train t0 off@+20,+100,+200,end | cz | target t0 off | cz')
for i in range(20):
    a=offs(Otr,i); b=offs(Otg,i)
    sa = 'none' if a is None else f"{a[0]:3d} " + ' '.join(f"{x*1000:+5.1f}" for x in a[1]) + ' | ' + ' '.join(f"{x:.3f}" for x in a[2])
    sb = 'none' if b is None else f"{b[0]:3d} " + ' '.join(f"{x*1000:+5.1f}" for x in b[1]) + ' | ' + ' '.join(f"{x:.3f}" for x in b[2])
    print(f"{i:2d} | {sa} || {sb}")
```