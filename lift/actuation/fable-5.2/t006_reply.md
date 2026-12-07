HYPOTHESIS: The 2-step action delay (together with the softer, about kp 25, arm controller) destabilises the policy's fast feedback loops, so the arm commands oscillate with a period of about 8 steps during the final descent; this wobble pushes the gripper output across zero early, the fingers close while the grip site is still 1 to 2 cm too high, and the cube is pinched near its top and slips or hangs too low.

The grasp geometry confirms the mis-timed close: fingers start closing with the grip site on average 1.6 cm above the cube centre in the target versus 0.6 cm in training, and they stop on the cube 1.3 cm above versus 0.2 cm, while the descent speed is 0.0016 m per step against 0.0023 (joints 1 and 3 are saturated at +1 in both, so this slowdown cannot be bought back by a larger output). The matched pair shows something more specific: in training the gripper command ramps smoothly through zero at an offset of 2.1 cm, whereas in the target the joint 2 command swings between -1 and +1 every 8 steps or so and the gripper command swings with it, crossing zero at 3.7 cm. So I now suspect the early close is driven by the oscillation and not by the position reading. I will test this causally: at each target trigger step, find the training step of the matched episode with the same vertical offset, then swap one observation group at a time (velocities, accelerations, positions and so on) from training into the target observation and see which swap brings the gripper command back below zero. I will also quantify the oscillation during descent per joint in both environments. If swapping velocity and acceleration restores the training gripper command, the fix should target how the network reads those fast signals under delay.

```python
import numpy as np
W = {n: load_original(n) for n in NAMES}

def act(obs, Wd=W):
    return policy_act(Wd, obs)

# sanity: policy reproduces recorded actions
print('max abs diff recorded vs recomputed actions: train %.2e target %.2e' % (
    np.abs(act(otr.reshape(-1, 60)) - atr.reshape(-1, 8)).max(), np.abs(act(otg.reshape(-1, 60)) - atg.reshape(-1, 8)).max()))

groups = {k: v for k, v in OBS_FIELDS.items()}
def first_sustained_close(a, e, n=2):
    s = a[e, :, 7] > 0
    for t in range(20, 495):
        if s[t:t + n].all():
            return t
    return None

rows = []
for e in range(20):
    ttg = first_sustained_close(atg, e)
    ttr0 = first_sustained_close(atr, e)
    if ttg is None or ttr0 is None or ttg < 30 or ttr0 < 30:
        continue
    zt = otg[e, ttg, 9]
    # training step during descent (before its own trigger) with the same vertical offset
    cand = np.arange(30, ttr0 + 1)
    ttr = cand[np.argmin(np.abs(otr[e, cand, 9] - zt))]
    ot, on = otg[e, ttg].copy(), otr[e, ttr].copy()
    r = dict(ep=e, t_tg=ttg, t_tr=ttr, z_tg=round(float(zt), 4), z_tr=round(float(otr[e, ttr, 9]), 4), z_trig_tr=round(float(otr[e, ttr0, 9]), 4),
             a7_tg=round(float(act(ot[None])[0, 7]), 2), a7_tr=round(float(act(on[None])[0, 7]), 2))
    for k, s in groups.items():
        x = ot.copy(); x[s] = on[s]
        r[k[:9]] = round(float(act(x[None])[0, 7]), 2)
    x = ot.copy(); x[31:45] = on[31:45]
    r['vel+acc'] = round(float(act(x[None])[0, 7]), 2)
    rows.append(r)
import pandas as pd
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 40)
df = pd.DataFrame(rows)
print(df.to_string(index=False))
print('\nmean a7 after swapping each group from train into target-trigger obs:')
print(df.drop(columns=['ep', 't_tg', 't_tr']).mean().round(3).to_string())

# oscillation during the descent phase (steps 40 .. first close), per joint: std of first difference of actions and of joint acc
def osc(o, a, eps):
    da, acc, vel = [], [], []
    for e in eps:
        t1 = first_sustained_close(a, e)
        if t1 is None or t1 < 60: continue
        da.append(np.abs(np.diff(a[e, 40:t1, :], axis=0)).mean(0))
        acc.append(np.abs(o[e, 40:t1, 38:45]).mean(0))
        vel.append(np.abs(o[e, 40:t1, 31:38]).mean(0))
    return np.mean(da, 0), np.mean(acc, 0), np.mean(vel, 0)
da_tr, acc_tr, vel_tr = osc(otr, atr, range(20))
da_tg, acc_tg, vel_tg = osc(otg, atg, range(20))
print('\ndescent phase mean |a_t - a_{t-1}|  train :', da_tr.round(3))
print('descent phase mean |a_t - a_{t-1}|  target:', da_tg.round(3))
print('descent phase mean |joint_acc|      train :', acc_tr.round(3))
print('descent phase mean |joint_acc|      target:', acc_tg.round(3))
print('descent phase mean |joint_vel|      train :', vel_tr.round(4))
print('descent phase mean |joint_vel|      target:', vel_tg.round(4))
```