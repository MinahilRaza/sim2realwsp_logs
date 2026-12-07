HYPOTHESIS: unknown (divergence starts at first handle contact: handle_qpos and hinge differ right at step 19 in ep0, so the handle/latch/door responds differently to the same contact)

The first divergence in ep0 appears at step 19 with handle_qpos differing by 0.009 rad and hinge by 0.0015 rad — i.e. at the moment of first contact with the handle, the handle responds differently to the same push, consistent with a change in handle/door dynamics (stiffness, damping, friction, or mass). I will now plot the time series (distance to handle, handle_qpos, hinge_qpos, gripper opening, and per-joint actions) for several matched pairs to see what happens in the target: whether the handle turns more slowly, returns (spring), or the door resists pulling.

```python
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, axes = plt.subplots(5, 4, figsize=(20, 16))
for col, e in enumerate([0,2,3,19]):
    for row,(name,fn) in enumerate([('dist', lambda o: np.linalg.norm(o[:,10:13],axis=1)), ('handle_qpos', lambda o:o[:,13]), ('hinge', lambda o:o[:,6]), ('gripper_qpos0', lambda o:o[:,60]), ('eef_z', lambda o:o[:,51])]):
        ax=axes[row,col]; ax.plot(fn(o_tr[e]),label='train'); ax.plot(fn(o_tg[e]),label='target'); ax.set_title(f'ep{e} {name}'); ax.legend()
plt.tight_layout(); plt.savefig('/work/ts_compare.png')
# print coarse numbers
for e in [0,2,3,19]:
    for env,o in [('tr',o_tr),('tg',o_tg)]:
        hq=o[e,:,13]; print(env, e, 'handle_qpos @', [f"{hq[t]:.2f}" for t in [20,40,60,80,100,150,200,300,400,499]], 'hinge @', [f"{o[e,t,6]:.2f}" for t in [60,100,150,200,300,400,499]])
```