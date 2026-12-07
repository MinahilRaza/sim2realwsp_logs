HYPOTHESIS: the cube is about three times heavier in the target environment; when a finger lands on the misaligned cube, the heavy cube does not yield or slide to the middle of the fingers, so it stays about 10 mm off-centre in y in the closed hand, and the joint-1 (shoulder) component of the policy's sideways-reach reflex then presses the hand down instead of lifting – the stall and the jams; in addition the weight loads the arm in every hold, and tipped cubes freeze the policy.

The matched pairs confirm the centring claim. In episode 6 the training cube goes from +10.4 mm to +4.1 mm off-centre within ten steps and reaches zero later, with fingers at 21.5 and 26.0 mm. The target cube stays at +10.2 to +10.7 mm for 400 steps with fingers at 15.0 and 33.9 mm. In the two jams one finger is still fully open (40.2 and 39.2 mm), meaning it is sitting on top of the cube. Normal target holds also show more finger asymmetry (spread 2.9 mm against 0.7 mm in training). In normal holds |y offset| is below 6 mm in 99% of steps in both environments, so the reflex is dormant there and editing it should have small side effects.

I will now construct the first candidate edit (call it F1). I measure, by finite differences over closed-gripper training states, the direction in the second hidden layer along which the y-offset reading moves, and remove the joint-1 output's readout of that direction (a rank-1 change to one row of W2). Offline checks:

- **Recorded stall and jam states:** the vertical drive should rise above the target load (0.058).
- **Approach states:** actions should be unchanged, since joint 1 is saturated there.
- **Normal holds:** the equilibrium height should move by less than about 2 mm.

I evaluate the edit in memory only at this stage; nothing is saved yet.

```python
def hidden1(Wx, O):
    return policy_forward(Wx, O)[4]

# closed-gripper training states: holds plus the closing/lift phase
closed_tr = np.concatenate([sample(mtr, To, 1500), To[:, 88:110:2].reshape(-1, 60)])
closed_tr = closed_tr[opening(closed_tr) < 65]
def gy_shift(O, d):
    O = O.copy(); O[:, 8] += d; return O
d = 0.003
u_each = (hidden1(W, gy_shift(closed_tr, d)) - hidden1(W, gy_shift(closed_tr, -d))) / (2 * d * 1000)   # per mm
u = u_each.mean(0)
print('n closed-gripper states', len(closed_tr), '| |u| =', np.linalg.norm(u).round(4), '| mean cosine of per-state direction with u:', np.mean(u_each @ u / (np.linalg.norm(u_each, axis=1) * np.linalg.norm(u))).round(3))
print('readout of u by each output row (action change per mm of g2c y):', (W['W2'] @ u).round(4))
# direction consistency across groups
for gn in ('ep6 stall', 'ep16 jam', 'ep18 jam', 'approach t=30-75', 'target hold'):
    O = grp[gn]; ue = ((hidden1(W, gy_shift(O, d)) - hidden1(W, gy_shift(O, -d))) / (2 * d * 1000)).mean(0)
    print(f'   {gn:18s}: cosine with u {ue @ u / np.linalg.norm(ue) / np.linalg.norm(u):+.3f} | a1 response per mm {W["W2"][1] @ ue:+.4f}')

def make_F1(Wb, strength=1.0):
    Wn = {k: v.copy() for k, v in Wb.items()}
    r = Wn['W2'][1]
    Wn['W2'][1] = r - strength * (r @ u) / (u @ u) * u
    return Wn
WF1 = make_F1(W)
print('relative change of W2 row 1: |delta|/|row| =', (np.linalg.norm(WF1['W2'][1] - W['W2'][1]) / np.linalg.norm(W['W2'][1])).round(3))

print('\ngroup: base drive -> F1 drive | a1 mean base -> F1 | mean |d a1| | a1 response to +5 mm g2c y: base -> F1')
for gn, O in grp.items():
    v0, a0_ = drive_and_grip(W, O); v1, a1_ = drive_and_grip(WF1, O)
    r0 = (policy_act(W, gy_shift(O, 0.005))[:, 1] - a0_[:, 1]).mean(); r1 = (policy_act(WF1, gy_shift(O, 0.005))[:, 1] - a1_[:, 1]).mean()
    print(f'  {gn:22s}: drive {v0.mean():+.3f} -> {v1.mean():+.3f} | a1 {a0_[:,1].mean():+.3f} -> {a1_[:,1].mean():+.3f} | mean|d a1| {np.abs(a1_[:,1]-a0_[:,1]).mean():.3f} | gy response {r0:+.3f} -> {r1:+.3f}')

# raw (unclipped) a1 in approach: how deep in saturation?
raw = policy_forward(W, grp['approach t=30-75'])[5][:, 1]; raw1 = policy_forward(WF1, grp['approach t=30-75'])[5][:, 1]
print('\napproach raw a1 (before clipping): base min %.2f median %.2f | F1 min %.2f median %.2f' % (raw.min(), np.median(raw), raw1.min(), np.median(raw1)))
```