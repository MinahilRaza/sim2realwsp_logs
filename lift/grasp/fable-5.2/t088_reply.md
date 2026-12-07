HYPOTHESIS: The target cube is about 3x heavier, so the arm sags under load in holds, and the cube is not pushed to the finger centre during grasping, leaving an off-centre clamp whose sideways-error reading (g2c_y, finger asymmetry) and tilt reading drive the hand down or freeze it.

The hold table shows the policy does not regulate cube height to a set point. The final cube height is hand height plus where the cube sits in the fingers, which ranges from -20 to +8 mm. The policy raises the hand when the cube sits low in the fingers, but in the target this compensation falls short: the hand ends 7.4 mm (ep1) and 11.5 mm (ep2) below its training twin, against only 1-3 mm for cubes held high in the fingers. That is far more than the 2 mm of sag I estimated from an average loop slope, so the policy's vertical stiffness is probably much weaker for these low-in-hand grasps.

Under the edit the late-hold drive rises by +0.11 to +0.12 in ep1 and ep2, more than the plain +0.037 feed-forward. To turn that into millimetres without assuming an average slope, I will compute per-episode drive-versus-height curves. Using the validated kinematics, I shift the hand and cube together vertically, keeping orientation fixed and the grasp unchanged, and find the height where the edited policy's drive equals the load level the original policy balanced in that episode. If the predicted end heights for ep1 and ep2 come out near 48-50 mm or above, the margin is restored and I can finalise. If the curves are so flat that the equilibrium is poorly defined, I will report the hold margin as uncertain.

```python
import numpy as np
orig = {n: load_original(n) for n in ['W0','b0','W1','b1','W2','b2']}; ed = current_weights()
def rotvec_err(Ra, Rb):
    # small rotation taking Rb to Ra, as a vector (world frame)
    Rd = Ra @ Rb.T
    return 0.5*np.array([Rd[2,1]-Rd[1,2], Rd[0,2]-Rd[2,0], Rd[1,0]-Rd[0,1]])
def pose(q):
    R, t_ = fk_RT(q[None]); return (base + t_[0] + R[0] @ ptool), R[0]
def jac6(q, eps=1e-6):
    p0, R0 = pose(q); J = np.zeros((6, 7))
    for i in range(7):
        dq = np.zeros(7); dq[i] = eps
        p1, R1 = pose(q + dq)
        J[:3, i] = (p1 - p0)/eps; J[3:, i] = rotvec_err(R1, R0)/eps
    return J
def shift_state(o, dz):
    # same grasp, hand and cube raised by dz (m), orientation kept; minimal joint change (iterated pseudo-inverse)
    q = o[10:17].copy(); p0, R0 = pose(q); target = p0 + np.array([0, 0, dz])
    for _ in range(6):
        p, R = pose(q); err = np.concatenate([target - p, rotvec_err(R0, R)])
        q = q + np.linalg.pinv(jac6(q)) @ err
    p, R = pose(q)
    oc = o.copy(); oc[10:17] = q; oc[17:24] = np.cos(q); oc[24:31] = np.sin(q)
    oc[45:48] = o[45:48] + (p - p0); oc[0:3] = o[0:3] + (p - p0)
    return oc, np.linalg.norm(p - target)
def drive1(W, o):
    a = policy_act(W, o[None])[0]; J = jac(o[None, 10:17])[0]
    return float(J[2] @ a[:7])
dzs = np.arange(-16, 31, 2) / 1000.0
def curves(o_list):
    c0 = np.zeros((len(o_list), len(dzs))); c1 = np.zeros_like(c0); ik = 0
    for i, o in enumerate(o_list):
        for j, dz in enumerate(dzs):
            oc, r = shift_state(o, dz); ik = max(ik, r)
            c0[i, j] = drive1(orig, oc); c1[i, j] = drive1(ed, oc)
    return c0.mean(0), c1.mean(0), ik
def crossing(curve, level):
    # stable equilibrium: drive falls through `level` as height rises; return the crossing nearest to dz=0 (mm), nan if none
    out = []
    for j in range(len(dzs)-1):
        a_, b_ = curve[j]-level, curve[j+1]-level
        if a_ >= 0 and b_ < 0: out.append(1000*(dzs[j] + (dzs[j+1]-dzs[j])*a_/(a_-b_)))
    if not out:
        return np.nan if curve[-1] < level else np.inf
    return out[int(np.argmin(np.abs(out)))]
np.set_printoptions(linewidth=220, precision=3, suppress=True)
print('height offsets (mm):', (1000*dzs).astype(int))
res = []
for e in [1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 17, 19]:
    o_list = [otg[e, t_] for t_ in (465, 475, 485, 495)]
    c0, c1, ik = curves(o_list)
    lvl = c0[np.argmin(np.abs(dzs))]            # load level balanced by the original policy in this episode
    z0 = crossing(c0, lvl); z1 = crossing(c1, lvl)
    ot_list = [otr[e, t_] for t_ in (465, 475, 485, 495)]
    t0, t1, _ = curves(ot_list); lvt = t0[np.argmin(np.abs(dzs))]; zt1 = crossing(t1, lvt)
    cz_end = 1000*(otg[e, 460:, 2].mean() - 0.8); czt_end = 1000*(otr[e, 460:, 2].mean() - 0.8)
    slope0 = (c0[np.argmin(np.abs(dzs-0.004))] - c0[np.argmin(np.abs(dzs+0.004))]) / 8.0
    res.append((e, lvl, slope0, z1, cz_end, cz_end + z1, lvt, zt1, czt_end, czt_end + zt1))
    print(f'ep{e:2d} target: load level {lvl:+.3f} | local slope {slope0:+.4f}/mm | edit shifts equilibrium by {z1:+5.1f} mm -> cube z {cz_end:5.1f} -> {cz_end+z1:5.1f} mm || train twin: level {lvt:+.3f}, edit shift {zt1:+5.1f} mm, cube {czt_end:5.1f} -> {czt_end+zt1:5.1f} | IK err {1000*ik:.3f} mm')
    if e in (1, 2):
        print('     orig curve:', c0); print('     edit curve:', c1)
res = np.array(res)
print('\nsummary target: mean edit shift %+.1f mm (min %+.1f, max %+.1f); predicted min end cube z %.1f mm | train twins: mean shift %+.1f (min %+.1f, max %+.1f)' % (np.nanmean(res[:,3][np.isfinite(res[:,3])]), np.nanmin(res[:,3]), np.nanmax(res[:,3][np.isfinite(res[:,3])]), np.nanmin(res[:,5]), np.nanmean(res[:,7][np.isfinite(res[:,7])]), np.nanmin(res[:,7]), np.nanmax(res[:,7][np.isfinite(res[:,7])])))
```