HYPOTHESIS: the cube is about three times heavier in the target environment; it is clamped off-centre between asymmetric fingers (a configuration absent from training), and the policy's extrapolated responses to both the off-centre cube reading and the asymmetric finger readings press the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The systematic scan found no further reading that the target pushes far outside the training range in closed-hand states. The meaningful low-variance directions are the finger and y-offset combinations already handled; the remaining high-ratio axes are numerically degenerate pairs (a joint angle against its own sine) with zero policy response. So I do not expect another hidden input pathway of this kind.

One failure source remains that no edit here addresses: corner pinches on diagonal cubes, which slip out under the heavy cube's weight even with the gripper fully commanded shut (episodes 0 and 8 drop and re-grasp repeatedly, so their final outcome is partly luck).

Before finishing I want two robustness checks on the saved edit:

- **Gate unit:** that the load feed-forward does not hinge on unit 125 alone – routing it through unit 191, or applying it as a plain bias, should give the same predicted hold shifts.
- **Per-episode view:** for all 20 target episodes, the mean vertical drive in every closed-hand phase before and after the edit, relative to what the heavy cube needs, so I can see that the 13 clean episodes are only nudged upward while the troubled ones change as intended.

```python
def build_ff_variant(kind):
    Wn = build2(W, m=0.0)                      # G1 + S1 + E1 without feed-forward
    if kind == 'unit 191':
        for i, c in C_LOAD.items(): Wn['W2'][i, 191] += c / 2; Wn['b2'][i] += c / 2
    elif kind == 'units 125+191':
        for i, c in C_LOAD.items(): Wn['W2'][i, 125] += c / 4; Wn['W2'][i, 191] += c / 4; Wn['b2'][i] += c / 2
    elif kind == 'plain bias':
        for i, c in C_LOAD.items(): Wn['b2'][i] += c
    elif kind == 'unit 125 (saved)':
        Wn = build2(W)
    return Wn
print('feed-forward routing variants: vertical drive by group')
kinds = ['none', 'unit 125 (saved)', 'unit 191', 'units 125+191', 'plain bias']
print(f'{"group":28s} ' + ' '.join(f'{k:>17s}' for k in kinds))
for gn, O in classes.items():
    print(f'{gn:28s} ' + ' '.join(f'{drive_and_grip(build_ff_variant(k), O)[0].mean():+17.3f}' for k in kinds))
h191 = {gn: policy_forward(build2(W, m=0.0), O)[4][:, 191].mean() for gn, O in classes.items()}
print('unit 191 mean by group (edited first layer):', {k: round(float(v), 2) for k, v in h191.items()})

print('\nper target episode: closed-hand steps (opening 20-65 mm, t>=86): mean vertical drive original -> saved, relative to the level needed (0.058); mean cube z; finger midpoint; g2c y')
for i in range(20):
    O = Go[i, 86:]; m_ = (opening(O) > 20) & (opening(O) < 65)
    if m_.sum() < 10:
        print(f'  ep{i:2d}: fewer than 10 closed-hand steps'); continue
    Oc = O[m_]; v0, a0_ = drive_and_grip(W, Oc); v1, a1_ = drive_and_grip(Wsaved2, Oc)
    lifted = Oc[:, 2] > 0.84
    print(f'  ep{i:2d}: n={m_.sum():3d} lifted {lifted.mean():.2f} | drive {v0.mean():+.3f} -> {v1.mean():+.3f} (surplus over 0.058: {v1.mean()-0.058:+.3f}) | cube z {(Oc[:,2].mean()-0.8)*1000:5.1f} | midpoint {mid(Oc).mean()*1000:+5.1f} mm | g2c y {Oc[:,8].mean()*1000:+5.1f} | a7>0 {np.mean(a0_[:,7]>0):.2f} -> {np.mean(a1_[:,7]>0):.2f} | outcome {"success" if tg["success"][i] else "FAIL"}')
```