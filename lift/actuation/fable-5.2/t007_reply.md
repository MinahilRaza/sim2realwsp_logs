HYPOTHESIS: The policy reads joint velocity to decide when to close the gripper, and in the target the arm's velocity for a given (saturated) command is only about 72 percent of the training value because the controller is softer (kp about 25) and delayed by 2 steps; the network interprets this low velocity as the end of the descent and closes 1 to 2 cm too early, pinching the cube near its top.

The swap test localises the early close to the joint velocity inputs: at the target trigger states the gripper command averages +0.118, the training state at the same vertical offset gives -0.106, and replacing only joint_vel with the training values moves the target command to -0.017, while replacing positions, accelerations, end-effector position or gripper state changes almost nothing (0.098 to 0.133). My oscillation idea for the descent phase was wrong: action chatter and joint acceleration are actually smaller in the target during descent. Descent velocities of joints 1 and 3 are 0.112 and 0.110 rad/s in the target against 0.157 and 0.154 in training, a ratio of 0.71, close to the 0.73 steady-state ratio that my remembered critically damped model gives for kp 25 versus 50, and those joints are saturated at +1 so the speed cannot be restored on the output side. This points to recalibrating what the network reads from joint velocity. Next I will find which joints' velocity inputs carry the effect, and scan a velocity input gain k on the recorded target observations: for each k, find where along the recorded descent the gripper command first turns positive (with the gripper state held open so the already-closing fingers do not contaminate the test) and compare that offset with the matched training trigger offset. If k near 1/0.72 = 1.4 brings the trigger offsets back to the training values and they vary smoothly with k, the velocity calibration explanation is confirmed.

```python
import numpy as np
mean, var, eps_n, clipv = NORM['obs_mean'], NORM['obs_var'], NORM['epsilon'], NORM['clip_obs'] if isinstance(NORM, dict) else None
print('NORM keys:', list(NORM.keys()) if isinstance(NORM, dict) else type(NORM))
std = np.sqrt(var + eps_n)
print('clip_obs', clipv, 'epsilon', eps_n)
print('joint_vel mean', mean[31:38].round(4), '\njoint_vel std ', std[31:38].round(4))
print('joint_acc mean', mean[38:45].round(4), '\njoint_acc std ', std[38:45].round(4))
print('joint_pos std ', std[10:17].round(4), '\ng2c std', std[7:10].round(4), 'eef std', std[45:48].round(4))

# 1) which joints' velocity carries the early-close effect: swap one joint's velocity at a time (train -> target trigger obs)
per_joint = np.zeros((len(rows), 7)); base = np.zeros(len(rows)); alltr = np.zeros(len(rows))
for i, r in enumerate(rows):
    ot, on = otg[r['ep'], r['t_tg']].copy(), otr[r['ep'], r['t_tr']].copy()
    base[i] = act(ot[None])[0, 7]; alltr[i] = act(on[None])[0, 7]
    for j in range(7):
        x = ot.copy(); x[31 + j] = on[31 + j]
        per_joint[i, j] = act(x[None])[0, 7]
print('\nmean a7 at target trigger obs: %.3f ; train obs same offset: %.3f' % (base.mean(), alltr.mean()))
print('mean a7 after swapping velocity of joint j only:', per_joint.mean(0).round(3))
print('mean target/train velocity ratio at these states, per joint:',
      np.round([np.mean([otg[r['ep'], r['t_tg'], 31 + j] for r in rows]) / np.mean([otr[r['ep'], r['t_tr'], 31 + j] for r in rows]) for j in range(7)], 3))

# pre-clip outputs of joints 1 and 3 during descent (how deep in saturation)
def preclip(obs, Wd=W):
    return policy_forward(Wd, obs)[5]
pc = preclip(otg[:, 60:100].reshape(-1, 60))
print('target descent steps 60..100: pre-clip output mean joints 1,3: %.2f %.2f ; frac >1: %.2f %.2f' % (pc[:, 1].mean(), pc[:, 3].mean(), (pc[:, 1] > 1).mean(), (pc[:, 3] > 1).mean()))

# 2) scan velocity input gain k on recorded target descents, gripper state held open
def trigger_offsets(o, k, hold_open=True, n=2, tmax=None):
    out = []
    for e in range(o.shape[0]):
        x = o[e].copy()
        x[:, 31:38] *= k
        if hold_open:
            x[:, 56:60] = o[e, 60, 56:60]
        a7 = act(x)[:, 7]
        s = a7 > 0
        t_tr = None
        for t in range(30, 300):
            if s[t:t + n].all():
                t_tr = t; break
        out.append((t_tr, o[e, t_tr, 9] if t_tr is not None else np.nan))
    return out
ztr = np.array([z for _, z in trigger_offsets(otr[:20], 1.0, hold_open=False)])
ztr_all = np.array([z for _, z in trigger_offsets(otr, 1.0, hold_open=False)])
print('\ntraining trigger offset g2c_z: matched mean %.4f sd %.4f ; all-100 mean %.4f sd %.4f' % (np.nanmean(ztr), np.nanstd(ztr), np.nanmean(ztr_all), np.nanstd(ztr_all)))
for k in [1.0, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]:
    res = trigger_offsets(otg, k)
    z = np.array([zz for _, zz in res]); tt = np.array([t if t is not None else -1 for t, _ in res])
    print('k=%.1f target trigger offset mean %.4f sd %.4f | mean (target - matched train) %.4f | mean trigger step %.1f | per-ep z: %s' % (
        k, np.nanmean(z), np.nanstd(z), np.nanmean(z - ztr), tt.mean(), np.round(z, 3)))
print('train matched per-ep z:', np.round(ztr, 3))
```