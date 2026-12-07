HYPOTHESIS: The target environment corrupts the cube-position observation (cube_pos and, through it, gripper_to_cube_pos) with a constant bias of about +1.0 cm in x plus white noise of about 3 mm std per axis at every step. The policy therefore aims its grasp about 1 cm off in x and receives jittery position inputs.

While the cube is at rest in the first 30 steps, training cube_pos x/y is perfectly constant, apart from a z settle that also happens in the training run. In the target it differs from the matched training value by a per-episode mean of +0.0088 to +0.0111 m in x, about 0 in y and z, plus step-to-step noise with std ≈ 0.0025–0.0035 m on all three axes. The arm observations match exactly. That is the signature of a sensor bias plus noise, not a real cube displacement. I can't yet rule out that the cube itself is physically placed 1 cm further in +x, so I need to see how the episodes unfold. Now I'll profile each target episode against its matched training episode:
- when the gripper reaches the cube;
- when the gripper closes;
- when the cube first lifts (is_success, which is computed from the true state) and whether it stays lifted;
- the final observed cube z.

If failures are missed or unstable grasps followed by slow re-grasping, a mis-aimed approach is the likely cause. Drops during lift would instead point to noise-driven gripper chatter.

```python
def profile(o,a,succ,iss,rew):
    rows=[]
    for e in range(o.shape[0]):
        d = np.linalg.norm(o[e,:,g2c],axis=1)
        reach = np.argmax(d<0.02) if (d<0.02).any() else -1
        close = np.argmax(a[e,:,7]>0) if (a[e,:,7]>0).any() else -1
        lift = np.argmax(iss[e]) if iss[e].any() else -1
        rows.append(dict(ep=e, succ=int(succ[e]), reach=reach, close=close, firstlift=lift,
                         frac_lift=iss[e].mean().round(3), lifted_last100=iss[e,-100:].mean().round(2),
                         zlast=o[e,-1,2].round(3), grip_closed_frac=(a[e,:,7]>0).mean().round(2),
                         ret=rew[e].sum().round(1)))
    return pd.DataFrame(rows)
p_tr = profile(o_tr, tr['actions'][:20], tr['success'][:20], tr['is_success'][:20], tr['rewards'][:20])
p_tg = profile(o_tg, tg['actions'], tg['success'], tg['is_success'], tg['rewards'])
print(pd.concat([p_tr.add_prefix('tr_'), p_tg.add_prefix('tg_')],axis=1).to_string())
```