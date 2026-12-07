HYPOTHESIS: The target pot body is 1.2x larger (16.8 cm instead of 14 cm; same handles). Each handle is therefore 2.8 cm higher in the world (pot centre +1.4 cm, handle offset +1.4 cm) and 1.4 cm farther out toward its robot. The policy's reach, apparently tied to the trained pot geometry, overshoots inward and grasps the handles badly.

Run 42 measured the geometry change directly:
- In the pot frame, handle offsets went from (0, ±0.155, 0.060) to (0, ±0.169, 0.074).
- Handle separation went from 0.310 to 0.338 m.
- Pot centre height went from 0.870 to 0.884 m.

All of these match a body enlarged by 1.2x (half-size 0.07 → 0.084) with handles of the same size attached to its walls. During the reach (steps 25-60), target grippers end up about 2-3 cm too far inward along y relative to their handles, against about 0-1 cm in training. Robot0 also sits about 1 cm high, consistent with the policy aiming at the old geometry.

Next I'll measure the grip-site offset from the handle in the pot frame. I'll compare its value at successful grasps in training with where the target arms actually go. That tells me the exact positional error the policy makes, and whether it scales with the geometry change (about 1.4 cm in y and 1.4-2.8 cm in z).

```python
def pot_frame_offsets(D):
    o = D['obs']; R = quat_to_mat(o[...,3:7])
    eef0 = o[...,54:57]; eef1 = o[...,104:107]
    d0 = np.einsum('etji,etj->eti', R, eef0 - o[...,7:10])   # eef - handle, pot frame
    d1 = np.einsum('etji,etj->eti', R, eef1 - o[...,10:13])
    return d0, d1
d0r,d1r = pot_frame_offsets(tr); d0t,d1t = pot_frame_offsets(tg)
ph_r = tr['phases']; ph_t = tg['phases']
# Offsets while grasped (phases after step correspond to obs at t+1; approximate with same t)
print('TRAIN grasp0 offset mean', d0r[ph_r[...,2]].mean(0).round(4), 'std', d0r[ph_r[...,2]].std(0).round(4))
print('TRAIN grasp1 offset mean', d1r[ph_r[...,3]].mean(0).round(4), 'std', d1r[ph_r[...,3]].std(0).round(4))
print('TARGET grasp0 offset mean', d0t[ph_t[...,2]].mean(0).round(4), 'n', ph_t[...,2].sum())
print('TARGET grasp1 offset mean', d1t[ph_t[...,3]].mean(0).round(4), 'n', ph_t[...,3].sum())
# typical offsets over time windows in target failures vs successes vs train
fail = tg['success']==0
for w in [(20,40),(40,80),(80,200),(200,500)]:
    s=slice(*w)
    print(w,'TRAIN d0',d0r[:,s].mean((0,1)).round(3),'d1',d1r[:,s].mean((0,1)).round(3),
          '| TGT-fail d0',d0t[fail,s].mean((0,1)).round(3),'d1',d1t[fail,s].mean((0,1)).round(3),
          '| TGT-succ d0',d0t[~fail,s].mean((0,1)).round(3),'d1',d1t[~fail,s].mean((0,1)).round(3))
# gripper closure: finger qpos
for nm,D in [('train',tr),('target',tg)]:
    g0=D['obs'][...,65]-D['obs'][...,66]; g1=D['obs'][...,115]-D['obs'][...,116]
    print(nm,'finger opening r0 t=30,60,150,400', [g0[:,t].mean().round(4) for t in (30,60,150,400)],
          'r1', [g1[:,t].mean().round(4) for t in (30,60,150,400)])
```