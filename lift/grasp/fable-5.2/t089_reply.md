HYPOTHESIS: The target cube is about 3x heavier, so the arm sags under load in holds, and the cube is not pushed to the finger centre during grasping, leaving an off-centre clamp whose sideways-error reading (g2c_y, finger asymmetry) and tilt reading drive the hand down or freeze it.

The last run has a sampling flaw, so I discard its equilibrium numbers. The "load levels" came out at +0.70 and -0.54 where the 40-step averages in run 87 were about +0.05. The policy's hold actions alternate strongly from one step to the next, driven by its joint velocity and acceleration feedback, and I sampled only four steps spaced 10 apart, all at the same parity. The drive that matters is the average over that fast cycle.

I will redo the computation with 20 consecutive steps per episode (t = 480..499), so both phases are averaged, and vectorise the inverse kinematics to keep it fast. The validity check is that the level at zero shift now reproduces about +0.05 for target holds and about +0.02 for training holds. Then I read off where the edited policy's averaged drive curve crosses each episode's own load level. If the level check fails, the method is not usable and I fall back on the run 87 drive differences with the measured local slope.

```python
import numpy as np
orig = {n: load_original(n) for n in ['W0','b0','W1','b1','W2','b2']}; ed = current_weights()
def pose_b(q):
    R, t_ = fk_RT(q); return base + t_ + np.einsum('nij,j->ni', R, ptool), R
def rv_b(Ra, Rb):
    Rd = np.einsum('nij,nkj->nik', Ra, Rb)
    return 0.5*np.stack([Rd[:,2,1]-Rd[:,1,2], Rd[:,0,2]-Rd[:,2,0], Rd[:,1,0]-Rd[:,0,1]], 1)
def jac6_b(q, eps=1e-6):
    p0, R0 = pose_b(q); J = np.zeros((q.shape[0], 6, 7))
    for i in range(7):
        dq = np.zeros(7); dq[i] = eps
        p1, R1 = pose_b(q + dq)
        J[:, :3, i] = (p1 - p0)/eps; J[:, 3:, i] = rv_b(R1, R0)/eps
    return J
def shift_b(o, dz):
    # o: (N,60); same grasp raised by dz (m) with orientation kept; minimal joint change
    q = o[:, 10:17].copy(); p0, R0 = pose_b(q); target = p0 + np.array([0, 0, dz])
    for _ in range(4):
        p, R = pose_b(q); err = np.concatenate([target - p, rv_b(R0, R)], 1)
        q = q + np.einsum('nij,nj->ni', np.linalg.pinv(jac6_b(q)), err)
    p, R = pose_b(q)
    oc = o.copy(); oc[:, 10:17] = q; oc[:, 17:24] = np.cos(q); oc[:, 24:31] = np.sin(q)
    oc[:, 45:48] = o[:, 45:48] + (p - p0); oc[:, 0:3] = o[:, 0:3] + (p - p0)
    return oc, np.linalg.norm(p - target, axis=1).max()
def drive_b(W, o):
    a = policy_act(W, o); J = jac(o[:, 10:17])
    return np.einsum('nj,nj->n', J[:, 2, :], a[:, :7])
dzs = np.arange(-12, 27, 2) / 1000.0
def curves(o):
    c0 = np.zeros(len(dzs)); c1 = np.zeros(len(dzs)); ik = 0
    for j, dz in enumerate(dzs):
        oc, r = shift_b(o, dz); ik = max(ik, r)
        c0[j] = drive_b(orig, oc).mean(); c1[j] = drive_b(ed, oc).mean()
    return c0, c1, ik
def crossing(curve, level):
    out = []
    for j in range(len(dzs)-1):
        a_, b_ = curve[j]-level, curve[j+1]-level
        if a_ >= 0 and b_ < 0: out.append(1000*(dzs[j] + (dzs[j+1]-dzs[j])*a_/(a_-b_)))
    if not out:
        return np.nan if curve[-1] < level else np.inf
    return out[int(np.argmin(np.abs(out)))]
i0 = int(np.argmin(np.abs(dzs)))
# step-to-step alternation check
dd = drive_b(orig, otg[1, 480:500])
print('ep1 target, original drive at t=480..499 (per step):', np.round(dd, 2), '| mean %.3f' % dd.mean())
np.set_printoptions(linewidth=220, precision=3, suppress=True)
print('height offsets (mm):', (1000*dzs).astype(int))
res = []
for e in [1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 17, 19]:
    c0, c1, ik = curves(otg[e, 480:500]); lvl = c0[i0]
    z0 = crossing(c0, lvl); z1 = crossing(c1, lvl)
    t0, t1, _ = curves(otr[e, 480:500]); lvt = t0[i0]; zt1 = crossing(t1, lvt)
    ztarget_on_train_state = crossing(t0, lvt + 0.038)   # where would the ORIGINAL policy hold the train twin's grasp under the heavy load
    cz_end = 1000*(otg[e, 480:, 2].mean() - 0.8); czt_end = 1000*(otr[e, 480:, 2].mean() - 0.8)
    slope0 = (c0[i0+2] - c0[i0-2]) / 8.0
    res.append((e, lvl, slope0, z1, cz_end, cz_end + z1, lvt, zt1, czt_end, czt_end + zt1, ztarget_on_train_state))
    print(f'ep{e:2d} target: level {lvl:+.3f} | slope {slope0:+.4f}/mm | edit shift {z1:+5.1f} mm -> cube z {cz_end:5.1f} -> {cz_end+z1:5.1f} || train twin: level {lvt:+.3f}, edit shift {zt1:+5.1f}, cube {czt_end:5.1f} -> {czt_end+zt1:5.1f}; orig under heavy load would sit {ztarget_on_train_state:+5.1f} mm | IK err {1000*ik:.4f} mm')
    if e in (1, 2):
        print('     orig curve:', c0); print('     edit curve:', c1)
res = np.array(res); fin = np.isfinite(res[:, 3])
print('\nsummary target: level mean %.3f | mean edit shift %+.1f mm (min %+.1f, max %+.1f); predicted min end cube z %.1f mm | train twins: level mean %.3f, mean shift %+.1f (min %+.1f, max %+.1f)' % (res[:,1].mean(), res[fin,3].mean(), res[fin,3].min(), res[fin,3].max(), np.nanmin(res[:,5]), res[:,6].mean(), np.nanmean(res[:,7]), np.nanmin(res[:,7]), np.nanmax(res[:,7])))
```