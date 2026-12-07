HYPOTHESIS: The 2-step action delay destabilises the arm's lateral and yaw control, carried by the roll and yaw joints 0, 2, 4 and 6 whose position gains (48 to 111 per radian) were tuned for an undelayed arm; their slow limit cycle (8 to 15 steps) feeds through the joint-velocity inputs into the gripper output, which closes too early during descent and opens for several consecutive steps during the hold.

The margin analysis supports a gain factor of about 0.5 on joints 0, 2, 4, 6. At the actual delay of 2 steps the largest stable factor per state has a median of 0.80 to 0.85 and a 5th percentile of 0.55 to 0.70, so 0.55 is at the edge for the worst few percent of target hold states while 0.5 keeps 99 to 100 percent stable; if the delay were 3 steps, 0.5 would still keep 86 to 100 percent stable. The very slow modes that remain are present in 0 to 4 percent of states in the original training loop as well, so they are not something the edit introduces. The slower descent alone moves the trigger only 3 mm higher, about what the arm travels during the gripper's own 2-step delay, so no input recalibration is needed. Before saving anything I will run the remaining offline checks on the candidate (joints 0, 2, 4, 6 at 0.5): where on the recorded training and target data its actions differ from the original, by phase; the first-harmonic amplitude of its commands on the recorded target limit cycles relative to the original, which must be below 1 for the oscillation to decay; and a look at the drops in target episodes 1 and 15 to confirm they coincide with gripper-open runs. I will also write the notes file.

```python
import numpy as np, os

g_cand, J_cand = 0.5, [0, 2, 4, 6]
W_B = scale_outputs(W, g_cand, J_cand)

# 1) where do the actions change (forward passes on all recorded data), by phase
def phases(o, a, d, e):
    tt = first_sustained_close(a, e)
    lifted = np.where(d['is_success'][e] > 0)[0]
    tl = lifted[0] if len(lifted) else 500
    tt = tt if (tt is not None and tt > 30) else min(90, tl)
    return {'reach (0..trigger-30)': slice(0, max(tt - 30, 1)), 'final descent': slice(max(tt - 30, 1), tt), 'grasp+lift': slice(tt, min(tl + 15, 500)), 'hold': slice(min(tl + 15, 500), 500)}
for nm, o, a, d in [('train', otr, atr, tr), ('target', otg, atg, tg)]:
    acc = {}
    for e in range(o.shape[0]):
        A0 = policy_act(W, o[e]); A1 = policy_act(W_B, o[e]); pre = policy_forward(W, o[e])[5]
        for ph, sl in phases(o, a, d, e).items():
            if sl.stop - sl.start < 2: continue
            acc.setdefault(ph, []).append(np.r_[np.abs(A1[sl] - A0[sl]).mean(0), np.abs(A0[sl]).mean(0), (np.abs(pre[sl][:, J_cand]) > 1).mean(0), (np.abs(g_cand * pre[sl][:, J_cand]) > 1).mean(0)])
    print('\n%s: mean |a_edit - a_orig| per action dim, by phase; then original saturation fraction and edited saturation fraction on joints %s' % (nm, J_cand))
    for ph, v in acc.items():
        v = np.mean(v, 0)
        print('  %-22s d=%s | sat orig %s -> edit %s' % (ph, v[:8].round(3), v[16:20].round(2), v[20:24].round(2)))

# 2) first-harmonic amplitude of edited vs original commands on recorded target oscillations (hold phase and final descent)
def harmonic_ratio(o, sl, Wd, j, period_range=(6, 20)):
    A0 = policy_act(W, o[sl])[:, j]; A1 = policy_act(Wd, o[sl])[:, j]
    T = len(A0); f = np.fft.rfftfreq(T); w = np.hanning(T)
    F0 = np.abs(np.fft.rfft((A0 - A0.mean()) * w)); F1 = np.abs(np.fft.rfft((A1 - A1.mean()) * w))
    band = (f >= 1 / period_range[1]) & (f <= 1 / period_range[0])
    k = np.argmax(np.where(band, F0, 0))
    return F1[k] / (F0[k] + 1e-12), 1 / f[k], F0[k] * 2 / w.sum()
print('\nTarget recordings: amplitude of the dominant slow component of the command, edited / original (must be < 1), per joint')
for label, getsl in [('hold 372..500', lambda e: slice(372, 500)), ('final descent', lambda e: slice(first_sustained_close(atg, e) - 48, first_sustained_close(atg, e)))]:
    R = []
    for e in range(20):
        if label.startswith('hold') and not tg['success'][e]: continue
        if first_sustained_close(atg, e) is None or first_sustained_close(atg, e) < 60: continue
        R.append([harmonic_ratio(otg[e], getsl(e), W_B, j) for j in J_cand])
    R = np.array(R)
    print('  %-14s ratio mean %s  (min %s, max %s) | period %s | original amplitude %s' % (label, R[:, :, 0].mean(0).round(2), R[:, :, 0].min(0).round(2), R[:, :, 0].max(0).round(2), np.median(R[:, :, 1], 0).round(1), R[:, :, 2].mean(0).round(2)))

# 3) drops in target episodes 1 and 15: gripper command runs before the cube leaves the hand
for e in [1, 15, 13]:
    z = otg[e, :, 2]; lifted = tg['is_success'][e] > 0
    drops = [t for t in range(1, 500) if lifted[t - 1] and not lifted[t]]
    print('\nTARGET ep %d: steps where the cube falls below the success height: %s' % (e, drops))
    for td in drops[:1]:
        t0 = max(td - 26, 0)
        print('   t   a7    gap     cube_z   g2c_z')
        for t in range(t0, min(td + 3, 500)):
            print('   %3d %+.2f %.4f  %.4f  %+.4f' % (t, atg[e, t, 7], otg[e, t, 56] - otg[e, t, 57], z[t], otg[e, t, 9]))

notes = """# Notes (updated after run 18)
## Diagnosis
- Target env = same task, but (1) every action (arm + gripper) is applied 2 control steps late (lag fit: single tap at lag 2, R2>0.99; first 2 steps no motion; reward check shows observations are current), (2) arm joint controller softer: response matches kp~25 (c_a 0.0013 vs 0.0025, d_a 0.045 vs 0.085, d_v 0.57 vs 0.42); steady speed per unit action 0.104 vs 0.147 rad/s (0.71).
- Target success 16/20 (train 91/100). Everything ~40 steps later.
- Failure mechanism: slow limit cycle (period 8-15 steps) on roll/yaw joints 0,2,4,6 (slow-band action rms 0.4-0.9 vs 0.01-0.03 in train during descent; hold: 1.9-3.4 vs 0.2-0.5). Gripper output reads joint_vel -> (a) gripper closes 1-2 cm too high (g2c_z at finger stop -0.013 vs -0.002) -> top pinch, slip, low cube; (b) in hold, runs of open commands (longest 8.6 avg, up to 32, vs 1.6 train) -> release.
- Causal checks: swapping joint_vel from train into target trigger obs moves a7 +0.118 -> -0.017 (train -0.106). Freezing joint_vel in hold: open fraction 0.24 -> 0.04. Freezing gripper inputs: no change (gripper own loop is not the cause). Gripper responds to sign of a7 only.
- Linear loop model (fitted joint response + finite-difference policy gain + kinematic fit) reproduces: train plant -> period-2 chatter; target plant -> slow unstable mode period ~11 at 75-91% of states; kp25+delay0 -> stable; kp50+delay2 -> worse. So delay is the cause, softer controller is calming.
- Position pathway is the unstable one (pos gain x0.5 -> unstable fraction 0.91->0.37; vel x2 -> all unstable).
## Fixes compared
- A: velocity lead (extrapolate position inputs by tau*v in W0): WORSE in model (radius 1.05 -> 1.19 at tau=0.1). Rejected.
- Uniform velocity-input rescale k>1: trigger even earlier. Rejected.
- Scaling arm outputs UP for the softer controller: kp50+delay2 result says worse. Rejected.
- B: output gain g on joints. {2}: insufficient. {2,4,6}@0.55: 3-14% unstable. {0,2,4,6}@0.55: 0-4%. all7@0.55: 0% but changes saturated descent/lift on joints 1,3 (untestable). 0.7 insufficient.
- Largest stable g on {0,2,4,6}: delay 2: median 0.80-0.85, 5th pct 0.55-0.70; delay 3: median 0.60-0.70, 5th pct 0.40-0.50. Dead-time rule gives 0.55.
- Current candidate: W2 rows and b2 entries of joints 0,2,4,6 multiplied by 0.5.
"""
os.makedirs('/work', exist_ok=True)
open('/work/notes.md', 'w').write(notes)
print('\nnotes written')
```