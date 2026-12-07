HYPOTHESIS: The target environment delays every action by 2 control steps and halves the arm controller stiffness (kp about 25), so the arm descends at about 70 percent of the speed the policy expects and responds late; the gripper closing, timed for the training arm, completes before the grip site reaches the cube centre, giving a high or off-centre pinch that slips or leaves the cube centre barely above 0.84 m.

The hold-phase numbers revise my earlier guess about sagging. The gripper holds at the same height in both environments (eef z 0.8634 training, 0.8632 target), and the mean hold action on the load-bearing joints is about doubled (joint 1: -0.032 to -0.058, joint 5: 0.013 to 0.030), exactly what halved stiffness requires, so the policy's own feedback already makes up the static torque. What differs is where the cube sits in the hand: cube z in hold is 0.8553 in the target against 0.8635 in training, so the cube hangs about 8 mm lower relative to the grip site, and in the failures it is 2 to 3.5 cm below or 3 cm off in x. Episode 4 shows the fingers closing while the grip site is still 2.5 cm above the cube centre, the cube being nudged up and slipping out, and this repeating. Hold-phase joint jitter is also 2 to 5 times larger in the target, which fits the delay. I will now measure the grasp geometry across all episodes in both environments (gripper-to-cube offset when the fingers start to close and when they stop on the cube, and the descent speed in the last few centimetres) and print a matched pair step by step around the grasp. If the offset at finger contact is systematically larger in the target and the descent speed lower, the timing explanation holds; if offsets match and only jitter differs, the delay-induced oscillation is the main cause instead.

```python
import numpy as np

def grasp_geometry(o, a, d):
    rows = []
    for e in range(o.shape[0]):
        gap = o[e, :, 56] - o[e, :, 57]
        g2c = o[e, :, 7:10]
        dist = np.linalg.norm(g2c, axis=1)
        # first time fingers have started to close after being open (gap < 0.075 after reaching > 0.078)
        opened = np.where(gap > 0.078)[0]
        if len(opened) == 0:
            rows.append([e] + [np.nan] * 9); continue
        t_open = opened[0]
        cl = np.where(gap[t_open:] < 0.075)[0]
        if len(cl) == 0:
            rows.append([e] + [np.nan] * 9); continue
        t_start = t_open + cl[0]
        # contact: gap change < 0.3 mm/step for 3 consecutive steps after start
        dg = np.abs(np.diff(gap))
        t_stop = np.nan
        for t in range(t_start, 495):
            if dg[t:t + 3].max() < 3e-4:
                t_stop = t; break
        # descent speed of eef z over the 10 steps before closing starts
        vz = (o[e, t_start, 47] - o[e, t_start - 10, 47]) / 10
        ts = int(t_stop) if not np.isnan(t_stop) else t_start
        rows.append([e, t_start, g2c[t_start, 2], np.linalg.norm(g2c[t_start, :2]), vz, ts, g2c[ts, 2], np.linalg.norm(g2c[ts, :2]), gap[ts], int(d['success'][e])])
    return np.array(rows, float)

cols = ['ep', 't_start', 'g2c_z@start', 'g2c_xy@start', 'eef_vz', 't_stop', 'g2c_z@stop', 'g2c_xy@stop', 'gap@stop', 'succ']
Gtr = grasp_geometry(otr, atr, tr)
Gtg = grasp_geometry(otg, atg, tg)
import pandas as pd
pd.set_option('display.width', 250)
print('TRAIN matched 0..19'); print(pd.DataFrame(Gtr[:20], columns=cols).round(4).to_string(index=False))
print('TARGET'); print(pd.DataFrame(Gtg, columns=cols).round(4).to_string(index=False))
print('\nmeans  train(all 100):', np.nanmean(Gtr, 0).round(4))
print('means  train(0..19) :', np.nanmean(Gtr[:20], 0).round(4))
print('means  target       :', np.nanmean(Gtg, 0).round(4))
print('train: success vs |g2c_z@stop|:', 'succ mean %.4f' % np.nanmean(np.abs(Gtr[Gtr[:, 9] == 1, 6])), 'fail mean %.4f' % np.nanmean(np.abs(Gtr[Gtr[:, 9] == 0, 6])))

def trace2(o, a, e, t0, t1):
    for t in range(t0, t1):
        print('   t=%3d eef_z=%.4f g2c=(%+.4f,%+.4f,%+.4f) cube_z=%.4f gap=%.4f a7=%+.2f a_arm=%s' % (
            t, o[e, t, 47], o[e, t, 7], o[e, t, 8], o[e, t, 9], o[e, t, 2], o[e, t, 56] - o[e, t, 57], a[e, t, 7], np.round(a[e, t, :7], 2)))
print('\nTRAIN ep 4'); trace2(otr, atr, 4, 68, 96)
print('\nTARGET ep 4'); trace2(otg, atg, 4, 92, 128)
```