HYPOTHESIS: In the target the lever never ends up between the gripper fingers. Training grasps always show a deflected finger before turning starts, while the target shows none, so the policy turns the handle by pressing it from outside and loses it as resistance grows. The trigger appears at first contact, where the target handle resists more and does not yield (stiction or spring).

Negative handle excursions occur in only 20% of training episodes, so the "lever yields upward" story is not the general mechanism. The robust difference is that 100% of training episodes show finger deflection by the lever before or at the start of turning, versus none in the target failures. To see exactly how engagement diverges, I will print step by step the first-contact-to-turning window (t 40-80) for matched episode 13. The fields are handle angle, relative position, finger width and asymmetry, and gripper command. I expect training to show the lever entering between the open fingers and deflecting one while the handle starts to turn. In the target I expect the eef to stop, or the handle to start turning without deflection, which would show the lever being pushed by the outside of the fingers.

```python
def eng(o,a,e,t0,t1,name):
    t=np.arange(t0,t1,2); v=o[e,t][:,S('handle_to_eef_pos')]
    df=pd.DataFrame({'t':t,'hq':o[e,t,hq][:,0],'h2ex':v[:,0],'h2ey':v[:,1],'h2ez':v[:,2],'f1':o[e,t,gq][:,0],'f2':o[e,t,gq][:,1],
                     'grip':a[e,t,7],'a0':a[e,t,0],'a1':a[e,t,1],'a2':a[e,t,2],'a3':a[e,t,3],'a5':a[e,t,5]})
    print(name); print(df.round(3).to_string(index=False))
eng(otr,atr,13,42,80,'TRAIN ep13'); eng(otg,atg,13,42,80,'TARGET ep13')
```