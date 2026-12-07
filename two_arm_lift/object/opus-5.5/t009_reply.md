HYPOTHESIS: The target pot is larger, so handles and rim are 2.8 cm higher and 1.4 cm further out. The approach trajectory is calibrated to the training geometry and the gripper gets stuck at the handle loop. I still need to decide between two causes: a physical block (the policy commands outward/down motion that doesn't happen), or a wrong policy fixed point (the policy itself stops commanding motion).

The FK model reproduces the recorded grip-site positions to 0.04 mm median error, with fitted base yaw ±90°, base positions as specified, and tool offset 0.2035 m. I can therefore map actions to commanded grip-site displacement, ΔP_cmd = FK(q + 0.05a) − FK(q), and compare it with the actual displacement between steps. I'll express both in the pot frame (out, lateral, up) for robot0 and robot1, in target failures, target successes and training, over the windows 20–40 and 40–150. A consistently large commanded outward/downward motion with near-zero actual motion would confirm a physical block. Small or incoherent commands would point to the policy's own fixed point.

```python
def cmd_and_actual(O, A, r, s0, s1):
    q = O[:, s0:s1, 19+50*r:26+50*r]; a = A[:, s0:s1, 8*r:8*r+7]
    p0 = fk_world(q, fkp[r]); pc = fk_world(q+0.05*a, fkp[r])
    cmd = pc-p0
    act = O[:, s0+1:s1+1, 54+50*r:57+50*r] - O[:, s0:s1, 54+50*r:57+50*r]
    h = O[:, s0:s1, 7+3*r:10+3*r]; p = O[:, s0:s1, 0:3]
    u = h[..., :2]-p[..., :2]; u/=np.linalg.norm(u,axis=-1,keepdims=True); v=np.stack([-u[...,1],u[...,0]],-1)
    toP = lambda w: np.stack([(w[...,:2]*u).sum(-1),(w[...,:2]*v).sum(-1),w[...,2]],-1)
    return toP(cmd), toP(act)
S = tg['success']
for r in [0,1]:
    for (s0,s1) in [(10,25),(25,45),(45,150)]:
        ct, at = cmd_and_actual(To, Ta, r, s0, s1); cr, ar = cmd_and_actual(Ro, Ra, r, s0, s1)
        print(f'robot{r} steps {s0}-{s1} mm/step (out,lat,up): cmd/actual  TRAIN', (cr.mean((0,1))*1000).round(2), (ar.mean((0,1))*1000).round(2),
              ' TG-fail', (ct[~S].mean((0,1))*1000).round(2), (at[~S].mean((0,1))*1000).round(2),
              ' TG-succ', (ct[S].mean((0,1))*1000).round(2), (at[S].mean((0,1))*1000).round(2))
```