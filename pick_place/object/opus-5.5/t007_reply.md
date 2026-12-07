HYPOTHESIS: The target carton is shorter: its centre rests 1.84 cm lower, so its top is about 3.7 cm lower if it is scaled about its centre. The policy only partly lowers its grasp height, so the fingers often close on the narrow gable top instead of the body, giving thin pinches that fail the pad-contact test, tip the carton, or drop it.

The two failures examined show two mechanisms. Seed 1 (target): the fingers close to only 0.6-1.4 cm opening, versus 4.9 cm in training, with the grip site 6.1 cm above the carton centre. The carton is still dragged and partly lifted, but the grasp test is never met and the carton is dropped at around step 200. That looks like a pinch on the thin top. Seed 15 (target): the grasp holds with a narrower 4.1 cm opening, then slips during the fast lift; the carton tips to 90° and is never re-grasped. To pin down the geometry I'll compare carton height when lying on its side in both environments, which tests whether width or depth changed. I'll also measure gripper opening and grasp-site-to-centre height across all grasps and attempted closures, and survey every target failure. A thin-pinch opening (<2 cm) concentrated at high relative grip heights would confirm the "grasping the top" mechanism.

```python
# lying-carton heights
def lying(d):
    res=[]
    for e in range(d['obs'].shape[0]):
        tl = tilt(d['obs'][e,:,S['milk_quat']]); m = d['obs'][e,:,9]
        sel = (tl>85)&(tl<95)&(np.abs(d['obs'][e,:,35:42]).sum(1)<0.5)
        if sel.sum()>5: res.append((e, np.median(m[sel])))
    return res
print('train lying', lying(tr)[:10]); print('target lying', lying(tg))
# survey failures: for each target failure, min eef z relative to milk z in steps 50-200, and gripper opening when grip_a>0 closed
for e in range(20):
    s = seeds_tg[e]; o = tg['obs'][e]; et = idx_tr[s]; o2 = tr['obs'][et]
    dz = o[:,51]-o[:,9]; dz2 = o2[:,51]-o2[:,9]
    q = o[:,60]-o[:,61]; q2 = o2[:,60]-o2[:,61]
    # first time gripper closes (q < 0.06 after step 30)
    tc = np.argmax((q<0.06)&(np.arange(500)>30)); tc2=np.argmax((q2<0.06)&(np.arange(500)>30))
    print(s, tg['success'][e], 'close@',tc,'dz %.3f'%dz[tc],'q+10 %.4f'%q[min(tc+10,499)], '| train close@',tc2,'dz %.3f'%dz2[tc2],'q+10 %.4f'%q2[min(tc2+10,499)], 'maxtilt tg %.0f tr %.0f'%(tilt(o[:,S['milk_quat']]).max(), tilt(o2[:,S['milk_quat']]).max()))
```