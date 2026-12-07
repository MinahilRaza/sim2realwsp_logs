HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; the saturated, heavily loaded elbow (joint 3) and joint 1 then advance too slowly relative to the other joints, a delay-induced 7-step oscillation further cuts their average push, and the policy's posture-based schedule lowers a1 once joint 1 passes about 0.8 rad, which in the failing door rotations happens while the handle is still near 1.05 rad, so it stalls.

The side-by-side traces make the stall mechanism concrete. In both environments a1 leaves saturation when joint 1 reaches about 0.77-0.80 rad: in training that happens at handle angle 1.42 (door already swinging), in a target success at 1.15-1.19, and in the target failure at 1.04, after which the handle creeps to 1.089 and stops. At equal handle angle the target arm is ahead in joints 0, 1 and 5 (by about 0.15, 0.13, 0.18 rad) and behind in the elbow, so handle progress per unit of posture change is lower. The elbow command is saturated in training too, so its 60% torque capacity cannot be restored by scaling. What can be restored is the part lost to oscillation: in target the pre-clip a3 swings between about 0.7 and 2.1 and a1 between 0.4 and 1.5 every few steps. Next I will quantify the mean clipped commands in the turn phase in both environments, and attribute the oscillating part of each action to the oscillating part of each input group using the measured Jacobian, to see which inputs carry the limit cycle.

```python
def turn_mask(D, n, lo=0.3, hi=1.0):
    h = np.abs(D['obs'][:n, :, 13]); return (h > lo) & (h < hi) & (D['obs'][:n, :, 6] < 0.1)

for name, D in (('train', tr), ('target', tg)):
    m = turn_mask(D, 20)
    A_ = D['actions'][:20][m]; P = act(D['obs'][:20][m])
    print(name, 'turn phase: mean clipped action', A_.mean(0).round(2), '\n      mean pre-clip', P.mean(0).round(2), '\n      std pre-clip ', P.std(0).round(2),
          '\n      fraction of steps saturated (|a|>=1):', (np.abs(A_) >= 0.999).mean(0).round(2))

# attribution of the oscillating part of actions to input groups (target, turn phase)
def highpass(x, k=9): return x - smooth(x, k)
n = 20
O = tg['obs'][:n]; m = turn_mask(tg, n)
base = act(O.reshape(-1, 64)).reshape(n, 500, 8)
hp_a = highpass(base.transpose(0, 2, 1).reshape(-1, 500)).reshape(n, 8, 500).transpose(0, 2, 1)
print('\nTARGET turn phase: std of oscillating (high-pass) part of pre-clip action:', hp_a[m].std(0).round(2))
print('reduction of that std when ONE input group is replaced by its 9-step moving average:')
for g, sl in OBS_FIELDS.items():
    O2 = O.copy(); O2[:, :, sl] = smooth(O[:, :, sl].transpose(0, 2, 1).reshape(-1, 500)).reshape(n, -1, 500).transpose(0, 2, 1)
    a2 = act(O2.reshape(-1, 64)).reshape(n, 500, 8)
    hp2 = highpass(a2.transpose(0, 2, 1).reshape(-1, 500)).reshape(n, 8, 500).transpose(0, 2, 1)
    print(f'  {g:18s}', hp2[m].std(0).round(2))
# all rate channels together
O2 = O.copy()
for g in ('joint_vel', 'joint_acc', 'gripper_qvel'):
    sl = OBS_FIELDS[g]; O2[:, :, sl] = smooth(O[:, :, sl].transpose(0, 2, 1).reshape(-1, 500)).reshape(n, -1, 500).transpose(0, 2, 1)
a2 = act(O2.reshape(-1, 64)).reshape(n, 500, 8)
hp2 = highpass(a2.transpose(0, 2, 1).reshape(-1, 500)).reshape(n, 8, 500).transpose(0, 2, 1)
print('  vel+acc+gripvel   ', hp2[m].std(0).round(2))

# size of oscillation of the rate inputs themselves (normalised units), turn phase, train vs target
for name, D in (('train', tr), ('target', tg)):
    mm = turn_mask(D, 20); X = (D['obs'][:20] - NORM['obs_mean']) / sig
    hpX = highpass(X.transpose(0, 2, 1).reshape(-1, 500)).reshape(20, 64, 500).transpose(0, 2, 1)
    print(name, 'high-pass std (normalised): joint_vel', hpX[mm][:, 35:42].std(0).round(2), 'joint_acc', hpX[mm][:, 42:49].std(0).round(2), 'grip_qvel', hpX[mm][:, 62:64].std(0).round(2), 'grip_qpos', hpX[mm][:, 60:62].std(0).round(2))
```