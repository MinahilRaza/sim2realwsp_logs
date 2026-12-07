HYPOTHESIS: The target gripper's command ramp is ~3x slower. The main failure (8 of 10) is that the policy's "descend while the fingers are closing, lift when they stop" rule reads finger velocity, which in the target is only one-third of the training closing speed, so lift starts before contact. A minor failure (2 of 10) comes from the release dead time growing from 7 to ~20 steps.

The release side has some margin. Training opens the gripper with the carton at about (0.025, 0.134) and it lands at a median (-0.006, 0.174). Target successes land shifted toward +y/-x (y up to 0.23, x down to -0.068) but inside the compartment, since the hand decelerates near the end of the carry. Only late-arriving carries overshoot. I'll focus first on the grasp, and test whether in training the lift really is triggered by the fingers stopping. At each training grasp onset I'll replace gripper_qvel with its value from 2-3 steps earlier (still closing) and check whether the lift/carry intent disappears; I'll also replace width with its earlier value. If the qvel swap alone suppresses the lift, the contact-detection-by-velocity mechanism is confirmed, and a velocity recalibration (fix A) is the right lever.

```python
rows=[]
for e in range(100):
    g=tr['phase_first_step'][e,1]
    if g<5: continue
    for back in [2,3]:
        t=g+1
        o=O_tr[e,t].copy(); ob=O_tr[e,t-1-back]
        if (ob[62]-ob[63]) > -0.03: continue   # earlier state must be clearly closing
        d0,_=intent_of(o[None])
        oq=o.copy(); oq[62:64]=ob[62:64]; dq,_=intent_of(oq[None])
        ow=o.copy(); ow[60:62]=ob[60:62]; dw,_=intent_of(ow[None])
        rows.append((e,back,o[62]-o[63],ob[62]-ob[63],d0[0,1],dq[0,1],dw[0,1],d0[0,2],dq[0,2],dw[0,2]))
dfg=pd.DataFrame(rows,columns=['e','back','v_now','v_prev','dy0','dy_qvelSwap','dy_wSwap','dz0','dz_qvelSwap','dz_wSwap'])
print(len(dfg)); print(dfg.groupby('back').median().round(2).T)
print(dfg.groupby('back').mean().round(2).T)
```