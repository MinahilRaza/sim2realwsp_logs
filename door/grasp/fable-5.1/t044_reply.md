HYPOTHESIS: the target gripper behaves differently (the earliest divergence is in gripper finger velocity; in target failures the fingers sit fully open at 0.040 while the policy's hooked-pull in training uses a partially closed gripper of ~0.015–0.035), so the hand loses the handle: the handle turn stalls (ep 14: 0.91 rad) or the handle slips and the door drifts shut (ep 1).

In target ep 1 the door reached 0.30 but the handle angle then relaxes from 1.57 to 1.46 and the hinge drifts back to 0.27 while the gripper opening sits at 0.040 and the grip distance at 0.046 m (train: 0.015 opening, 0.030 m) — the hand lost the handle. In ep 14 the handle turn stalls at 0.91 rad with the gripper fully open and 0.044 m away. In ep 5 the hand never gets close (0.035 m). I now check the gripper dynamics directly: how gripper_qpos responds to the gripper action a[7] in the first steps of matched episodes (identical actions, different finger velocity) and over the whole episode, to see whether the gripper is slower/weaker/has a different range in the target.

```python
A_tr = tr['actions'][:20]; A_tg = tg['actions']
i=0
print(" t | a7 train/target | g60 train target | g61 | qvel62 train target")
for t in range(0,12):
    print(f"{t:2d} | {A_tr[i,t,7]:+.3f} {A_tg[i,t,7]:+.3f} | {O_tr[i,t,60]:.4f} {O_tg[i,t,60]:.4f} | {O_tr[i,t,61]:.4f} {O_tg[i,t,61]:.4f} | {O_tr[i,t,62]:+.4f} {O_tg[i,t,62]:+.4f}")
# response model: delta g vs action across all data
def grip_resp(O,A):
    g=O[:,:,60]; a=A[:,:,7]
    dg=g[:,1:]-g[:,:-1]
    return g[:,:-1].ravel(), a[:,:-1].ravel(), dg.ravel()
g1,a1,d1=grip_resp(tr['obs'],tr['actions']); g2,a2,d2=grip_resp(tg['obs'],tg['actions'])
for lo,hi in [(-1,-0.5),(-0.5,0),(0,0.5),(0.5,1.01)]:
    m1=(a1>=lo)&(a1<hi); m2=(a2>=lo)&(a2<hi)
    print(f"a7 in [{lo},{hi}): train dg mean {d1[m1].mean():+.5f} (n={m1.sum()}), target dg mean {d2[m2].mean():+.5f} (n={m2.sum()})")
print("gripper qpos range train", tr['obs'][:,:,60].min(), tr['obs'][:,:,60].max(), "target", tg['obs'][:,:,60].min(), tg['obs'][:,:,60].max())
print("g61 range train", tr['obs'][:,:,61].min(), tr['obs'][:,:,61].max(), "target", tg['obs'][:,:,61].min(), tg['obs'][:,:,61].max())
```