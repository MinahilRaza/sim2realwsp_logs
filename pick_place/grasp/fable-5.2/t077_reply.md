HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton (or, for far cartons, the hand keeps pushing down until the fingers arrive and tilts it), and the release takes about 20 steps instead of 7, so the carton is carried 3-7 cm further before it drops.

On the recorded target arm states the replay with the original weights reproduces the recorded opening at the reversal to 2.3 mm on average, and the edited policy (+0.7) brings the gap to grasp opening from a median 14.6 mm to 3.9 mm in the ten failures and from 11.7 mm to 0 in the ten successes. But two of the clearest failures remain far off: seeds 0 and 18, where the closing drive sits flat near -0.4 until about 8 steps before the reversal, still end at 63 mm (gaps of 26 and 8 mm), and the result is very sensitive there (54-55 mm at +0.8). So the spread of the closing drive between episodes at the same stage of the approach is what limits a constant offset. I want to know what that spread depends on. I will take the fully-open closing drive at fixed lead times (16, 12 and 8 steps before the reversal) across training episodes and relate it descriptively to the approach geometry (height over the carton, offsets in the gripper frame, hand tilt, carton position and rotation, descent speed). If one or two readable quantities explain most of the spread, the offset can be made to depend on them through the network's own inputs.

```python
rows = []
for _, r in ls_tr.iterrows():
    if r.t_rev < 50: continue
    e = int(r.ep); o = D['tr']['obs'][e]
    for k in (16, 12, 8):
        t = int(r.t_rev) - k
        gval = open_drive(D['tr'], e, np.array([t]))[0, 7]
        zax = quat_rot_z(o[t:t+1, 52:56])[0]
        q0 = o[1, 10:14]; yaw = np.degrees(2*np.arctan2(q0[2], q0[3])) % 180
        rows.append(dict(seed=int(r.seed), k=k, g=gval, rz=1000*o[t, 2], rx=1000*o[t, 0], ry=1000*o[t, 1], absry=1000*abs(o[t, 1]), tilt=np.degrees(np.arccos(np.clip(-zax[2], -1, 1))),
                         mx=1000*o[0, 7], my=1000*o[0, 8], eefz=1000*o[t, 51], vz=1000*(o[t, 51] - o[t-3, 51])/3, hor=1000*np.linalg.norm(o[t, 49:51] - o[t, 7:9]),
                         yaw_s=np.sin(np.radians(2*yaw)), yaw_c=np.cos(np.radians(2*yaw)), jv=np.linalg.norm(o[t, 35:42]),
                         relq_x=o[t, 3], relq_y=o[t, 4], relq_z=o[t, 5], relq_w=o[t, 6], grasp_w=r.grasp_w, w_rec=D['tr']['width'][e, t]))
GG = pd.DataFrame(rows)
feats = ['rz', 'rx', 'ry', 'absry', 'tilt', 'mx', 'my', 'eefz', 'vz', 'hor', 'yaw_s', 'yaw_c', 'jv', 'relq_x', 'relq_y', 'relq_z', 'relq_w', 'grasp_w']
for k in (16, 12, 8):
    s_ = GG[GG.k == k]
    print('k=%d: g mean %.2f sd %.2f ; correlations: %s' % (k, s_.g.mean(), s_.g.std(), {f: round(float(np.corrcoef(s_[f].fillna(s_[f].median()), s_.g)[0, 1]), 2) for f in feats}))
    X = np.c_[np.ones(len(s_)), s_[['rz', 'rx', 'ry', 'tilt', 'mx', 'my', 'vz', 'hor']].values]
    for cols, nm in [([0, 1], 'rz'), ([0, 1, 2, 3], 'rz,rx,ry'), ([0, 1, 2, 3, 4], 'rz,rx,ry,tilt'), (list(range(9)), 'rz,rx,ry,tilt,mx,my,vz,hor')]:
        c, *_ = np.linalg.lstsq(X[:, cols], s_.g.values, rcond=None); res = s_.g.values - X[:, cols] @ c
        print('    descriptive fit on %-28s R2=%.2f  coefs=%s' % (nm, 1 - res.var()/s_.g.var(), np.round(c, 3)))
# input sensitivity of the closing drive: finite differences on the normalised inputs at k=12 states (mean over episodes)
st = [(int(r.ep), int(r.t_rev) - 12) for _, r in ls_tr.iterrows() if r.t_rev >= 50]
O = np.array([D['tr']['obs'][e, t] for e, t in st]); O[:, 60] = 0.0399; O[:, 61] = -0.0399; O[:, 62:64] = 0
base = pre_out(W, O)[:, 7]; sens = []
for j in range(64):
    Oj = O.copy(); Oj[:, j] += 0.25*std_[j]
    sens.append((pre_out(W, Oj)[:, 7] - base).mean()/0.25)
sens = np.array(sens); names = [None]*64
for nm, sl in OBS_FIELDS.items():
    for ii, j in enumerate(range(*sl.indices(64))): names[j] = f'{nm}[{ii}]'
top = np.argsort(-np.abs(sens))[:16]
print('\nclosing drive sensitivity per input standard deviation at k=12 (top 16):', [(names[j], round(float(sens[j]), 2)) for j in top])
```