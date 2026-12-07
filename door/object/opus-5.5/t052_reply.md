HYPOTHESIS: In the target the handle resists more, through a return spring and/or friction, and the gripper slips off near 0.9-1.0 rad. After that the policy keeps re-engaging from displaced, narrow-finger states where its turning drive is weak. The handle springs back and the episode gets stuck in a loop at low handle angles.

The tracking residual is not a usable force sensor: per step the arm moves only about 12-20% of the commanded 0.05a in every phase. That was the same in free space for both environments, so it mostly reflects controller lag, not load. The informative contrast is again the commands themselves. During target turning the policy commands joint 0 and 1 increments of only 0.004-0.018 rad, vs 0.034-0.050 in training and in the two target successes. Target failures also spend about 2766 steps in the 0.05-0.3 rad bin, while a training episode passes through it in about 20 steps. Next I will lay out full target failure episodes (3 and 13) at 10-step resolution and mark when the handle first slips and springs back. That shows whether the first turn attempt is training-like and fails only at high angle (a strength problem), or whether the policy's behaviour degrades before any slip.

```python
def show(o,a,e,t):
    v=o[e,t][:,S('handle_to_eef_pos')]
    df=pd.DataFrame({'t':t,'hq':o[e,t,hq][:,0],'hinge':o[e,t,hg][:,0],'h2ex':v[:,0],'h2ey':v[:,1],'h2ez':v[:,2],'w':width(o)[e,t],
                     'grip':a[e,t,7],'a0':a[e,t,0],'a1':a[e,t,1],'a2':a[e,t,2],'a3':a[e,t,3],'a5':a[e,t,5]})
    return df.round(3).to_string(index=False)
t=np.arange(40,320,10)
print('TARGET ep3'); print(show(otg,atg,3,t))
print('TRAIN ep3'); print(show(otr,atr,3,np.arange(40,200,10)))
```