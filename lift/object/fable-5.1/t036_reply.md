HYPOTHESIS: the target cube is ~17-20% larger and heavier; the policy's posture-defined hold set point is lowered by the wider/asymmetric finger readings, the bigger cube hangs lower in the fingers, and the heavier payload adds steady-state sag of the joint impedance controller, so the cube hovers ~1.3 cm lower and sags below 0.84 m; a secondary mode is a finger landing on top of / pinching the top of the wider cube because the descent carries a lateral offset along the finger axis and closes at a height learned for the smaller cube.

The hover analysis holds up: the eef does not drift in x during the hold despite the positive lateral components of the hold command (they are joint-space payload compensation), and the cube's height fluctuates only ±0.13 cm (sd) in a normal hold, so the predicted post-edit heights (mean 0.864 m, minimum 0.852 m) leave a comfortable margin; ep 1 is a precarious top-pinch grasp (cube centre 2 cm below the grip site) whose vertical oscillation (0.850-0.864 m eef) would also be shifted up by the edit. One side effect of the perceive-lower shift deserves compensation: the closing descent is ~0.0002 m/step slower and the onset up to 2 steps earlier, i.e. grasps ~0.2-0.4 cm higher on the cube, which in the target (where top-pinches already occur) is the wrong direction. I will test a small positive shift of the perceived gripper_to_cube z (the policy sees the cube centre 2-4 mm higher relative to the gripper, so it descends correspondingly further before closing): the offline check is that onset timing and closing descent speed return to the original values while approach/hover commands stay essentially unchanged.

```python
def shift_g2c_z(Wd_in, dzc):
    out = dict(Wd_in); out['b0'] = Wd_in['b0'] + Wd_in['W0'][:,9]*(dzc/sd[9]); return out
for dzc in [0.0, 0.002, 0.003, 0.004]:
    Wd = shift_g2c_z(cand, dzc)
    print('=== cand + g2c z shift %+.3f ===' % dzc)
    phase_report(Wd, otr, atr, range(100), dtr, 'train')
    d_on=[]
    for i in range(100):
        t1,t2 = onset_step(act(otr[i])), onset_step(act_w(Wd,otr[i]))
        if t1 is not None and t2 is not None: d_on.append(t2-t1)
    d_on_tg=[]
    for i in range(20):
        t1,t2 = onset_step(act(otg[i])), onset_step(act_w(Wd,otg[i]))
        if t1 is not None and t2 is not None: d_on_tg.append(t2-t1)
    print('  onset shift train: mean %+.2f min %d max %d | target: mean %+.2f min %d max %d' % (np.mean(d_on), min(d_on), max(d_on), np.mean(d_on_tg), min(d_on_tg), max(d_on_tg)))
    ptg = predict_hover(Wd, otg, held_eps, htg.cubez.values); print('  predicted target hover: mean %.4f min %.4f' % (ptg.mean(), ptg.min()))
```