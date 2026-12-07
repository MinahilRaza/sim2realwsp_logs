HYPOTHESIS: The target cube is larger and much heavier. With the grasp mode on, its extra payload torque makes the arm sag, since the policy has only proportional height feedback; several target episodes end near the 0.84 m threshold. ep2 fails separately, after an approach collision with the larger cube.

With the timing fixed, the grasp-mode gate (unit 125) turns on at first two-pad contact: median −2 steps in train and −1 in target, 90% within ±4 steps. Real lift-off follows 5–6 steps later. So the feedforward arrives when the cube is grasped, not during the approach. Gate-on steps with no contact and the cube on the table are 3.5% in train and 3.9% in target, similar in both. These are mostly the collision episodes (target 6, 16, 18), where the gate fires 50–200 steps before a proper two-pad grasp. ep2 is the one target episode that never achieves a two-pad grasp; it ends with the cube on the table at 0.8246. I will look at it in detail, against its training twin and against all training failures. I want to see whether a collision leaves the policy stuck in a state unique to the larger cube (e.g. a tilted cube, or hovering with the gate on), or whether it is the same weakness seen in training. If ep2's stuck state involves the gate being on without a grasp, my gated feedforward could make that state worse or better. That would matter for choosing between E1 and E2.

```python
def quat_tilt(q):  # angle between cube z-axis and world z (deg), q = x,y,z,w
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    zz = 1-2*(x*x+y*y); return np.degrees(np.arccos(np.clip(zz,-1,1)))
def yaw_rel(O):  # cube yaw mod 90 vs eef yaw (approx, deg)
    q = O[...,3:7]; x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    cy = np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    q2 = O[...,48:52]; x,y,z,w = q2[...,0],q2[...,1],q2[...,2],q2[...,3]
    ey = np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
    return ((cy-ey+45) % 90) - 45
h1g_,_ = run(orig, tg['obs']); h1t_,_ = run(orig, tr['obs'])
gfg = grasp_flag(tg); gft = grasp_flag(tr)
def show(D_, h_, gf_, e, ts):
    O = D_['obs'][e]; A_ = D_['actions'][e]
    for t_ in ts:
        print(f'  t{t_:3d} cz {O[t_,2]:.4f} tilt {quat_tilt(O[t_,3:7]):5.1f} yawrel {yaw_rel(O[t_]):6.1f} g2c(mm) {np.round(O[t_,7:10]*1000,1)} gap {1000*(O[t_,56]-O[t_,57]):5.1f} a7 {A_[t_,7]:+.2f} h125 {h_[e,t_,125]:+.2f} grasp {gf_[e,t_]:.2f}')
print('TARGET ep2'); show(tg, h1g_, gfg, 2, list(range(60,140,8))+[200,300,400,499])
print('TRAIN ep2'); show(tr, h1t_, gft, 2, list(range(60,120,10)))
fails = np.where(~tr['success'].astype(bool))[0]
print('train failures', fails.tolist(), 'final z', tr['obs'][fails,-1,2].round(4).tolist())
print('train failures max cube z', tr['obs'][fails,:,2].max(1).round(4).tolist())
print('target ep yaw_rel at t=60 (deg):', np.round(yaw_rel(tg['obs'][:,60]),1).tolist())
```