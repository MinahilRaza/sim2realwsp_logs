HYPOTHESIS: the cube is about three times heavier in the target environment; contacts that the light cube forgave (finger landing on a cube 12–16 mm off in y, or corner pinches on a diagonal cube) become stalls, jams, slips and tipped cubes, and the policy has no recovery once the cube lies on another face because the tilt reading is far outside its training range.

The sideways response is not weak: a 5 mm cube offset produces about 2.7 mm per step of commanded sideways speed, mostly through joint 2 and almost entirely through the gripper-to-cube y reading. So the 5–15 mm offset at descent is a deliberate fixed point of a stiff loop. The relative reading is balanced against absolute-position readings, which reproduces the measured relation (offset at descent about 0.18–0.23 times cube y plus 5.5 mm). Amplifying the relative reading would double an already high loop gain, and it also acts in holds, where a +5 mm in-hand y offset already pushes the hold down by about 0.5 mm per step. I therefore set the alignment edit aside as too risky to verify without closed-loop runs. That same hold-phase finding explains the episode 6 stall: with the cube 10 mm off-centre and 11 mm below the grip point, the policy keeps "reaching" sideways and down while it lifts. Next I will measure how the vertical drive, in holds, stalls, jams and approach states, depends on each height reading separately (cube height, gripper height, their difference). The aim is to find the reading that sets the hold height, and to see whether shifting it leaves the approach and the closing decision untouched – the prerequisite for a "hold higher" edit and for gating a load compensation.

```python
def drive_and_grip(Wx, O):
    a = policy_act(Wx, O)
    Jz = jac_b(O[:, 10:17])[:, 2, :]
    return (Jz * a[:, :7]).sum(1), a

grp = {
    'train hold': sample(mtr, To, 600), 'target hold': sample(mtg, Go, 600),
    'ep6 stall': Go[6, 130:499], 'ep16 jam': Go[16, 110:400], 'ep18 jam': Go[18, 110:390],
    'approach t=30-75': To[:, 30:76:3].reshape(-1, 60),
    'pre-close t=76-84': To[:, 76:85].reshape(-1, 60),
    'closing/lift t=85-104': To[:, 85:105].reshape(-1, 60),
}
def pert(O, name):
    O = O.copy()
    if name == 'cube z -5':   O[:, 2] -= 0.005
    if name == 'cube z -10':  O[:, 2] -= 0.010
    if name == 'cube z +10':  O[:, 2] += 0.010
    if name == 'eef z -10':   O[:, 47] -= 0.010
    if name == 'cube&eef z -10': O[:, 2] -= 0.010; O[:, 47] -= 0.010
    if name == 'g2c z -5':    O[:, 9] -= 0.005
    if name == 'g2c z +5':    O[:, 9] += 0.005
    if name == 'g2c y -> 0':  O[:, 8] = 0
    if name == 'g2c y -5':    O[:, 8] -= 0.005
    return O
names = ['cube z -5', 'cube z -10', 'cube z +10', 'eef z -10', 'cube&eef z -10', 'g2c z -5', 'g2c z +5', 'g2c y -5', 'g2c y -> 0']
print('mean change in vertical drive (Jz.a) | change in a7 | fraction of a7 sign flips ; slope reference: hold drive falls 0.02 per mm of real height')
for gn, O in grp.items():
    v0, a0_ = drive_and_grip(W, O)
    print(f'\n{gn}: n={len(O)} base drive {v0.mean():+.3f}  a7 mean {a0_[:,7].mean():+.2f} (frac>0 {np.mean(a0_[:,7]>0):.2f})  mean g2c (x,y,z) mm ({O[:,7].mean()*1000:+.1f},{O[:,8].mean()*1000:+.1f},{O[:,9].mean()*1000:+.1f})')
    for nme in names:
        v, a = drive_and_grip(W, pert(O, nme))
        print(f'   {nme:15s}: d drive {(v - v0).mean():+.3f} | d a7 {(a[:,7]-a0_[:,7]).mean():+.3f} flips {np.mean(np.sign(a[:,7]) != np.sign(a0_[:,7])):.3f} | d|arm a| {np.abs(a[:,:7]-a0_[:,:7]).mean():.3f}')
```