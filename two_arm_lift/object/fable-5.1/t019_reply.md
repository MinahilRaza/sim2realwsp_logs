HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is an open-loop shoulder swing (joint 2 action saturated at +1, carrying ~23 of ~18 mm/step net descent) whose end point is set by the arm's perceived joint configuration, not by the handle height, so with the raised rim the fingertips reach the rim while the gripper is still over the pot wall, hook on it, and the arm wedges.

The decomposition shows the descent is almost entirely joint 2 (shoulder) at saturation (97-99% of approach steps), whereas the lateral servo acts through joints 1, 3 and 6 — so faster lateral motion is hard to obtain (joint 2 cannot go faster, and lateral joints are partly saturated), but the *height* of the arc can be shifted by changing what configuration the policy believes the shoulder is in. If the policy perceives q2 as q2+Δ (consistently in q, cos q, sin q — an exactly affine transformation of the normalised inputs, hence a legal W0/b0 edit), it should stop its swing Δ earlier, i.e. ~0.46·Δ m higher: Δ≈0.06 rad ≈ 2.8 cm, matching the raised handles. I will test this counterfactually on recorded observations: in training approach/plateau states the intended descent should weaken, and in the hold phase the shoulder action should respond like a position servo (so the equilibrium pot height shifts up by ~2.8 cm rather than destabilising). I'll also compare an eef-z perception shift for the same purpose.

```python
def shift_q2(o, dq, robots=(0,1)):
    o=o.copy()
    for r in robots:
        qs=F[f'robot{r}_joint_pos']; cs=F[f'robot{r}_joint_pos_cos']; ss=F[f'robot{r}_joint_pos_sin']
        q = o[..., qs.start+1] + dq
        o[..., qs.start+1] = q; o[..., cs.start+1]=np.cos(q); o[..., ss.start+1]=np.sin(q)
    return o
print('clip_obs', NORM['clip_obs'])
rng=np.random.default_rng(4)
for dq in [0.03,0.06,0.10]:
    for robot in (0,1):
        d_app=[]; d_plat=[]; da_hold=[]; d_hold=[]
        for _ in range(60):
            e=rng.integers(0,100)
            for t, store in [(rng.integers(5,20), d_app), (rng.integers(22,40), d_plat), (rng.integers(150,450), d_hold)]:
                o=O_tr[e,t]; o2=shift_q2(o,dq)
                b0=intended_motion(o,act(o[None])[0],robot); b1=intended_motion(o2,act(o2[None])[0],robot)
                store.append(b1-b0)
                if store is d_hold: da_hold.append(act(o2[None])[0]-act(o[None])[0])
        d_app=np.array(d_app); d_plat=np.array(d_plat); d_hold=np.array(d_hold); da_hold=np.array(da_hold)
        j = 1 if robot==0 else 9
        print(f'dq={dq} robot{robot}: Δintended (in,along,up) mm/step: approach {np.round(d_app.mean(0)*1000,1)}, plateau {np.round(d_plat.mean(0)*1000,1)}, hold {np.round(d_hold.mean(0)*1000,1)} | hold Δa[q2]={da_hold[:,j].mean():+.3f} (±{da_hold[:,j].std():.2f}), mean|Δa| all {np.abs(da_hold).mean():.3f}')
```