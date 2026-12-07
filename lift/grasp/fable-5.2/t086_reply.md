HYPOTHESIS: The target cube is about 3x heavier, so the arm sags under load in holds, and the cube is not pushed to the finger centre during grasping, leaving an off-centre clamp whose sideways-error reading (g2c_y, finger asymmetry) and tilt reading drive the hand down or freeze it.

In the open-hand tipped-cube states the edited policy matches the original policy on an equivalent upright cube (difference 0.04-0.06), as designed. The surprise is that this behaviour is itself a strong, saturated sideways hand motion (about -2.7 mm/step in y in episodes 37 and 84) even though the sideways error to the cube is only a few millimetres. That could be a genuine learned manoeuvre, or it could be extrapolation driven by some other out-of-range reading in these states, such as a tipped cube's remaining z and w quaternion components or the arm posture.

I will test this with counterfactual forward passes. First I sweep the yaw of the equivalent upright cube over the full range and see whether the sideways command persists. Second I list which normalised inputs are extreme in these states. Third I replace each extreme input by a typical value to see which reading causes the saturated action. If the motion vanishes for ordinary yaw values, the quaternion reading is still out of range after the tilt edit and I should say so, or handle it. If it persists, it comes from the arm state, which is outside what an edit can sensibly address.

```python
import numpy as np
orig = {n: load_original(n) for n in ['W0','b0','W1','b1','W2','b2']}; ed = current_weights()
mu = NORM['obs_mean'] if isinstance(NORM, dict) else None
E = otr.shape[0]
opening = otr[..., 56] - otr[..., 57]; g2c = np.linalg.norm(otr[..., 7:10], axis=-1); tl = tilt_deg(otr)
m_open_tip = (opening > 0.07) & (g2c > 0.03) & (tl > 45)
# reference distribution: all upright-cube training observations (normalised)
flat = otr.reshape(-1, 60); up = tilt_deg(flat) < 2
Xn_ref = normalize(flat[up][::5])
print('upright training reference: quat z range', flat[up][:, 5].min().round(3), flat[up][:, 5].max().round(3), '| quat w range', flat[up][:, 6].min().round(3), flat[up][:, 6].max().round(3))
names60 = [None]*60
for k, sl in OBS_FIELDS.items():
    for j, i in enumerate(range(sl.start, sl.stop)): names60[i] = f'{k}[{j}]'
lo, hi = np.percentile(Xn_ref, 0.5, axis=0), np.percentile(Xn_ref, 99.5, axis=0)
for e in [84, 37, 86]:
    o = otr[e][m_open_tip[e]]; om = np.median(o, 0)[None]
    xn = normalize(om)[0]
    out = [(names60[i], round(float(om[0, i]), 3), round(float(xn[i]), 2), (round(float(lo[i]), 2), round(float(hi[i]), 2))) for i in range(60) if (xn[i] < lo[i] - 0.3 or xn[i] > hi[i] + 0.3) and i not in (3, 4)]
    print(f'\nep{e}: quat (x,y,z,w) = {np.round(om[0,3:7],3)}; inputs outside the upright-training 0.5-99.5 pct range (name, raw, normalised, range):')
    for r in out: print('    ', r)
    # yaw sweep on the equivalent upright cube with the ORIGINAL policy
    res = []
    for th in np.linspace(0, 2*np.pi, 13)[:-1]:
        for sgn_ in (1, -1):
            ou = om.copy(); ou[0, 3:5] = 0; ou[0, 5] = sgn_*np.sin(th/2); ou[0, 6] = sgn_*np.cos(th/2)
            a = policy_act(orig, ou)[0]; v = jac(ou[:, 10:17])[0] @ a[:7] * 2.5
            res.append((int(np.degrees(th)), sgn_, round(float(v[1]), 2), round(float(v[2]), 2), round(float(a[7]), 2)))
    print('   yaw sweep, ORIGINAL policy on upright cube at this state (yaw deg, quat sign, vy, vz, a7):')
    print('    ', res)
    ae = policy_act(ed, om)[0]; ve = jac(om[:, 10:17])[0] @ ae[:7] * 2.5
    print(f'   EDITED policy on the actual state: v = {np.round(ve, 2)}, a7 {ae[7]:+.2f}')
    # which input group causes the sideways command? replace groups by values from a normal approach state at the same hand-to-cube distance
    # find reference state: upright cube, open hand, original first approach, closest g2c vector
    cand = flat[up & ((flat[:, 56] - flat[:, 57]) > 0.07)]
    j = np.argmin(np.linalg.norm(cand[:, 7:10] - om[0, 7:10], axis=1)); ref = cand[j]
    aref = policy_act(orig, ref[None])[0]; vref = jac(ref[None, 10:17])[0] @ aref[:7] * 2.5
    print(f'   nearest normal upright state (g2c {np.round(1000*ref[7:10],0)} mm): original v = {np.round(vref, 2)}, a7 {aref[7]:+.2f}')
    groups = {'cube_pos': [0,1,2], 'cube_quat zw': [5,6], 'g2c': [7,8,9], 'joint pos/cos/sin': list(range(10,31)), 'joint vel/acc': list(range(31,45)), 'eef_pos': [45,46,47], 'eef_quat(+site)': list(range(48,56)), 'gripper q/qd': [56,57,58,59]}
    for gname, idx in groups.items():
        oc = om.copy(); oc[0, idx] = ref[idx]
        a = policy_act(ed, oc)[0]; v = jac(om[:, 10:17])[0] @ a[:7] * 2.5
        print(f'      edited policy with {gname:20s} taken from the normal state: v = {np.round(v, 2)}, |arm a| {np.abs(a[:7]).mean():.2f}, a7 {a[7]:+.2f}')
```