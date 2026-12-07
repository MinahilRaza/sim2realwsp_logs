HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's dive-and-close macro runs open-loop in height at a world height tuned to the tall carton, so the fingers close above or at the short carton's top and the grasp fails.

My earlier lateral estimate used a steady-response model that overestimates sideways motion about twofold on recorded steps (model 1.77 against actual 0.79 mm per step), so its "equilibrium at +1.7 cm" is too uncertain to act on. The question still matters: the gate keeps the fingers open for roughly 5-8 extra steps of the dive, and if open-finger readings bias the arm sideways along the closing axis, the carton could end up against one finger. I will measure this as a field instead of a single regression. Starting from genuinely open-fingered late-approach states, I will displace the hand along the gripper's closing axis by -2 to +2 cm and downward by 0, 2 and 4 cm, and read off the original policy's commanded sideways velocity as a function of the true carton offset. A zero crossing near the usual grasp offset (about 0 to +1 cm) with a restoring slope means the open hand stays centred while it sinks. A crossing far from it means the gate needs a companion correction.

```python
def true_rel(o):
    R = Rot.from_quat(o[:, 52:56]); return R.inv().apply(o[:, 7:10]-o[:, 49:52])
def gframe(o, v):
    return Rot.from_quat(o[:, 52:56]).inv().apply(v)
def lateral_field(d, name, W):
    X = approach_states(d, 0.07, 0.10)
    if len(X) > 600: X = X[np.random.RandomState(1).choice(len(X), 600, replace=False)]
    print(name, 'n', len(X), '| recorded true rel (gripper frame) mean', np.round(true_rel(X).mean(0),4), 'std', np.round(true_rel(X).std(0),4))
    Rg = Rot.from_quat(X[:, 52:56])
    for dzv in (0.0, -0.02, -0.04):
        line = '   hand lowered %.0f cm: '%(-dzv*100)
        for dy in (-0.02, -0.01, 0.0, 0.01, 0.02):
            dw = Rg.apply(np.tile([0, dy, 0], (len(X),1))) + np.array([0,0,dzv])
            Xd, _, err_ = displace(X, dw)
            ry = true_rel(Xd)[:,1].mean()
            vg = gframe(Xd, cart_cmd(Xd, raw_out(W, Xd)))*1000
            line += ' rel_y %+.3f -> cmd v_y %+5.1f (v_z %+5.1f) |'%(ry, vg[:,1].mean(), vg[:,2].mean())
        print(line)
lateral_field(tg, 'TARGET, original', Worig)
lateral_field(tr, 'TRAIN, original', Worig)
lateral_field(tg, 'TARGET, edited', Wed)
```