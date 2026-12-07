HYPOTHESIS: the target door has a sticking zone early in the opening (hinge around 0.15–0.2 rad, where the latch bolt clears the frame) that is harder to pass than in training. While the door stalls there the hand keeps pushing, finger 1 yields at the hand's speed and is pushed to its limit, and the grasp turns into a hook.

The integrator test did not support the "a7 sign dithering" explanation. At the same integrator level (c_mean > 0.6, gripper mostly saturated closed), 80% of target episodes slip against 8% in training. So the cause is physical, not a policy-side a7 issue. Ep 0 showed the door almost stalling (0.0013 rad/step) at hinge 0.16–0.18 while finger 1 retracted at constant speed. I'll test that directly: hinge speed against hinge angle, and the hand-minus-handle y slide against hinge angle, for train and target, using all steps after the handle has been turned.

```python
bins=np.array([0.0,0.03,0.06,0.1,0.14,0.18,0.22,0.26,0.30,0.34,0.38,0.41])
def hinge_profile(O,A,S):
    v=[];sl=[];n=[];a7=[];q1=[]
    # steps where handle>1.45 (turned)
    H=O[:,:-1,hg]; dH=O[:,1:,hg]-O[:,:-1,hg]; turned=np.abs(O[:,:-1,hq])>1.45
    dy=(O[:,1:,51-49+49-0:0+0] if False else None)
    eefy=O[:,:,50]; hy=O[:,:,4]
    slide=(eefy[:,1:]-eefy[:,:-1])-(hy[:,1:]-hy[:,:-1])   # hand y velocity minus handle y velocity
    a_pull=np.linalg.norm(A[:,:-1,:7],axis=-1)
    res=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        m=turned&(H>=lo)&(H<hi)
        res.append((f"{lo:.2f}-{hi:.2f}",m.sum(),dH[m].mean()*1000,slide[m].mean()*1000,O[:,:-1,60][m].mean(),a_pull[m].mean(), (dH[m]<0.0015).mean()))
    return pd.DataFrame(res,columns=['hinge bin','n','dHinge mrad/step','slide mm/step','q1','|a_arm|','frac slow'])
print("TRAIN"); print(hinge_profile(O_tr,A_tr,S_tr).round(3).to_string())
print("TARGET"); print(hinge_profile(O_tg,A_tg,S_tg).round(3).to_string())
```