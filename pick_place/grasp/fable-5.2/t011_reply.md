HYPOTHESIS: The target gripper's command integrator is about 3.3x slower, so grip and release each arrive about 10–12 steps late relative to the arm's unchanged schedule; the policy's gripper read-out (a sum of many staged "phase" units) starts closing and opening too late for this gripper, and it only succeeds when its own pre-closing during the approach happens to have narrowed the fingers enough.

The decomposition shows the gripper output is built from many saturating hidden units that flip at different stages: one group (124, 59, 222, 120, 225, 146, 238, 241, 180) flips 12–30 steps before the open command, another (150, 132, 134, 6, 121, 110) flips in the last 0–6 steps; the top 20 units carry about −3.8 of the −4.8 drop. The same units flip the other way at the firm close, so no single unit separates "approach" from "late carry", and the read-out is distributed. That tells me the fix belongs in the gripper read-out row (W2[7], b2[7]), which leaves the arm's behaviour for a given state untouched, and that it must use context: more closing drive during the approach, earlier opening drive during the carry. Before designing it I need to understand why training pre-closes in some episodes and not others, since the target failures are the no-pre-close cases. I will relate the opening at the firm close to carton position, yaw, and approach geometry in training, and describe the approach-phase gripper output with a simple descriptive model (for understanding only).

```python
from scipy.spatial.transform import Rotation as Rsc

# per training episode: carton start position, yaw, firm close step, opening at firm close, grasped width
rows = []
for e in range(100):
    if tc_tr[e] < 0: continue
    q = O_tr[e, 0, 10:14]
    yaw = Rsc.from_quat(q).as_euler('zyx')[0]
    g = tr['phase_first_step'][e, 1]
    wg = finger_width(O_tr[e, min(g + 5, 499)]) * 1000 if g > 0 else np.nan
    # minimum opening reached before the firm close (pre-closing depth)
    wmin = finger_width(O_tr[e, 20:tc_tr[e] + 1]).min() * 1000
    rows.append(dict(ep=e, x=O_tr[e, 0, 7], y=O_tr[e, 0, 8], yaw=np.degrees(yaw) % 90, tc=tc_tr[e], w_tc=w_tc_tr[e], wmin=wmin, w_grasp=wg, succ=tr['success'][e]))
df = pd.DataFrame(rows)
print(df[['x', 'y', 'yaw', 'tc', 'w_tc', 'wmin', 'w_grasp']].corr().round(2).to_string())
df['preclose'] = df.w_tc < 75
print('\nshare of training episodes with pre-closing (<75 mm at firm close):', df.preclose.mean())
print(df.groupby('preclose')[['x', 'y', 'yaw', 'tc', 'w_grasp', 'succ']].mean().round(3).to_string())
print('\nby carton y tercile:'); df['ybin'] = pd.qcut(df.y, 3)
print(df.groupby('ybin', observed=True)[['w_tc', 'tc', 'preclose', 'succ']].mean().round(2).to_string())
print('\nby carton x tercile:'); df['xbin'] = pd.qcut(df.x, 3)
print(df.groupby('xbin', observed=True)[['w_tc', 'tc', 'preclose', 'succ']].mean().round(2).to_string())

# descriptive model of the approach-phase gripper pre-activation (for understanding only)
X = []; Y = []
for e in range(100):
    if tc_tr[e] < 0: continue
    for t in range(15, tc_tr[e]):
        o = O_tr[e, t]
        X.append([o[2], finger_width(o), o[62] - o[63], o[0], o[1], o[51] - 0.8, o[7], o[8], 1.0]); Y.append(Z_tr[e, t, 7])
X = np.array(X); Y = np.array(Y)
coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
names = ['relz(m)', 'width(m)', 'closing vel sum', 'relx', 'rely', 'eef z', 'milk x', 'milk y', 'const']
pred = X @ coef
print('\nDescriptive linear model of a7 pre-activation during approach (training), R^2 =', 1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean()) ** 2).sum())
for n, c, sd in zip(names, coef, X.std(0)):
    print(f'  {n:16s} coef {c:+9.2f}   coef*std {c*sd:+.3f}')
```