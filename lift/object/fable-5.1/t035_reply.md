HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube because the descent carries a lateral offset along the finger axis that the 8 cm opening no longer tolerates for a 4.9 cm rotated cube.

The lateral options are rejected: all of them move the grasp decision earlier in some episodes (onset up to 8-15 steps earlier, i.e. closing 1-2 cm too high) because the gripper command also depends on the gripper_to_cube y input, and they add joint-3 saturation; the collision mode will therefore remain, which I accept rather than risk the approach. Before finishing I check two things about the hover model: that the positive lateral components of the hold command (vx ≈ +0.0004-0.0008 under the candidate) are joint-space payload compensation rather than drift — verified if the recorded hover eef x does not drift despite the original +0.0004 command — and how much the held cube's height fluctuates within the hover (its standard deviation over the last 100 steps per episode, and the behaviour of the lowest predicted episode 1), to judge whether the predicted post-edit heights (mean 0.864 m, minimum 0.852 m) leave enough margin above 0.84 m.

```python
for name,o,idxs in [('train',otr,np.where(succ_tr)[0]),('target',otg,held_eps)]:
    drift = np.array([o[i,-1,45]-o[i,-100,45] for i in idxs]); vxcmd = np.array([vxy(act(o[i,-100:,:]))[:,0].mean() for i in idxs])
    sdz = np.array([o[i,-100:,2].std() for i in idxs]); rngz = np.array([o[i,-100:,2].max()-o[i,-100:,2].min() for i in idxs])
    print('%s hover: eef x drift over last 100 steps mean %+.4f (|.| mean %.4f) vs mean vx cmd*100 = %+.4f | cube z sd mean %.4f max %.4f ; range mean %.4f max %.4f' % (
        name, drift.mean(), np.abs(drift).mean(), vxcmd.mean()*100, sdz.mean(), sdz.max(), rngz.mean(), rngz.max()))
print('target ep 1 hover detail:'); trace(otg, atg, rtg, 1, list(range(400,500,10)))
print('target ep1 qsum, g2c over hover:', (otg[1,-100:,56]-otg[1,-100:,57]).mean().round(4), otg[1,-100:,7:10].mean(0).round(4))
```