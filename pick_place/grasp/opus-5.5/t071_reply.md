HYPOTHESIS: The target gripper's command ramp is about 3x slower in both directions. In the original policy the slow closing reads as nearly stopped, so the arm's lift latch fires before the fingers reach the carton. Fix A recalibrates the finger-velocity input by the ramp-speed ratio of about 3.

Run 69's percentile ratio is misleading. Training finger motion is dominated by short dithering transients (median 0.018 m/s width speed), so its percentiles do not measure the ramp rate. The target sits at its plateau of 0.0414 m/s width speed in both opening and closing, which already indicates a symmetric, rate-limited ramp. The right comparison is the plateau speed during sustained free runs.

I will select runs of at least 4 consecutive steps of free motion in one direction, away from the width limits, and take the median speed over steps 3 onwards. This is done separately for opening and closing in both environments. If both directions give a train/target ratio near 3.05, the symmetric recalibration factor is confirmed independently of the closing data used to set it.

```python
def plateau(O, sign, minrun=4):
    sp=[]
    for e in range(O.shape[0]):
        v=(O[e,:,62]-O[e,:,63])*sign; w=O[e,:,60]-O[e,:,61]
        ok=(v>0.01)&(w>0.012)&(w<0.075)
        t=0
        while t<500:
            if ok[t]:
                u=t
                while u<500 and ok[u]: u+=1
                if u-t>=minrun: sp.extend(v[t+2:u].tolist())
                t=u
            else: t+=1
    return np.array(sp)
for sign,nm in [(1,'opening'),(-1,'closing')]:
    ptr_=plateau(TRO,sign); ptg_=plateau(TGO,sign)
    print(nm,'train n',len(ptr_),'median %.4f'%np.median(ptr_),'| target n',len(ptg_),'median %.4f'%np.median(ptg_),'| ratio %.2f'%(np.median(ptr_)/np.median(ptg_)))
```