HYPOTHESIS: The target gripper fingers move about 3x slower, and the policy starts the lift/carry arm motion on its usual schedule. It drags and knocks over the carton before the fingers have closed, then fails to regrasp the toppled carton.

The seed-0 trace confirms this. In training the gripper closes at step ~75, contacts by step 80 (opening 0.038) and the arm lifts and carries from step ~85. In the target the arm starts carrying at the same step 85 while the opening is still 0.055 (carton ~0.05). By step 95 the carton centre drops from 0.88 to 0.835 m, meaning it has tipped over, and the later re-reach attempts never grasp. Before choosing a fix I need an exact model of the gripper difference: a rate limit versus a weaker gain, and whether a7 magnitude matters. I'll estimate per-step finger width change as a function of command and current width in free motion (no contact) for both environments. A constant-rate response independent of |a7| in the target would indicate a slower command ramp (speed parameter); a width-dependent rate would indicate a lower gain.

```python
def finger_stats(O, A, ph):
    w = O[:,:,60]-O[:,:,61]
    dw = w[:,1:]-w[:,:-1]          # change caused by action at t (obs t -> t+1)
    a = A[:,:-1,7]
    grasp = ph[:,:-1,1] | ph[:,1:,1]
    return w[:,:-1], dw, a, grasp
for name,(O,A,P) in {'train':(O_tr,A_tr,tr['phases']),'target':(O_tg,A_tg,tg['phases'])}.items():
    w,dw,a,g = finger_stats(O,A,P)
    # sustained command: a7 same sign for last 6 steps
    s = np.sign(a)
    sust = np.ones_like(a,dtype=bool)
    for k in range(1,6):
        sust[:,k:] &= (s[:,k:]==s[:,:-k]); sust[:,:k]=False
    free = ~g & sust & (w>0.055) & (w<0.075)  # mid-stroke, no contact
    for sg in [1,-1]:
        m = free & (s==sg)
        print(name, 'cmd',sg, 'n',m.sum(), 'dw/step median %.5f  p10 %.5f p90 %.5f'%(np.median(dw[m]),np.percentile(dw[m],10),np.percentile(dw[m],90)))
        # magnitude dependence
        for lo,hi in [(0,0.5),(0.5,0.9),(0.9,1.01)]:
            mm = m & (np.abs(a)>=lo)&(np.abs(a)<hi)
            if mm.sum()>5: print('   |a| in',lo,hi,'n',mm.sum(),'median dw %.5f'%np.median(dw[mm]))
```