HYPOTHESIS: The target plant's 2-step action delay (plus about 0.7× joint response) moves the policy's marginal closed-loop mode from harmless 10 Hz chatter (training) down to 1.5–2.5 Hz. At that low frequency the same marginal loop produces centimetre-scale eef swings during the approach, which spoil the grasp.

Run 54 corrects my framing. The gain margin is not smaller in target: critical gain is 1.14/1.07 (pre/hold) on the training plant vs 1.19/1.18 on the target plant, so the policy already runs near marginal stability in training. Margin-matching would therefore suggest g ≈ 1.05–1.10, i.e. no reduction. What differs is the frequency of the marginal mode. A lightly damped mode at 1.5–2.5 Hz moves the arm about 16–40× more in position than one at 10 Hz for the same velocity-noise level. So the right criterion is position excursion during approach, not stability margin. Pre-clip saturation is also much higher in target during the approach (|pre| > 1 in 21% of steps vs 11%), consistent with large swings. I now measure the swings directly in the data. I high-pass the eef trajectory (subtracting a 15-step moving average) in the 40 steps before contact, and compare xyz jitter in target vs training for matched episodes, separately for failures. Clearly larger jitter in target (largest in the failures) supports targeting position excursion in the model. Similar jitter would mean the grasp errors come from the approach timing instead.

```python
from scipy.ndimage import uniform_filter1d
def jitter(D, idxs):
    rows=[]
    for e in idxs:
        o=D['obs'][e]; a=D['actions'][e]
        tc=onset_from_a7(a[:,7]) or 120
        eef=o[:,F['eef_pos']]
        hp=eef-uniform_filter1d(eef,15,axis=0,mode='nearest')
        w=slice(max(0,tc-40),tc+10)
        sd=hp[w].std(0)*100
        # peak-to-peak lateral (xy) deviation of g2c during close window tc..tc+12
        g2c=o[:,F['gripper_to_cube_pos']]
        dxy=np.linalg.norm(g2c[tc:tc+12,:2],axis=1)
        rows.append(dict(ep=e,succ=int(D['success'][e]),sx=sd[0],sy=sd[1],sz=sd[2],dxy_close_max=100*dxy.max()))
    return pd.DataFrame(rows).set_index('ep').round(3)
jt=jitter(tg,range(20)); jr=jitter(tr,range(20)); jr100=jitter(tr,range(100))
print("TARGET mean", jt.mean().round(3).to_dict()); print("  failures", jt.loc[[1,2,4,15]].round(2).to_dict('index'))
print("TRAIN(0-19) mean", jr.mean().round(3).to_dict()); print("TRAIN(100) mean", jr100.mean().round(3).to_dict())
print("ratio target/train sd (matched):", (jt[['sx','sy','sz']].values/jr[['sx','sy','sz']].values).mean(0).round(2))
```