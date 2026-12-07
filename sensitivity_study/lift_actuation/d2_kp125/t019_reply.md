HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10). The arm wobbles and descends about 8 steps too early relative to its lateral convergence (xy error 26 mm versus 12 mm when 14 mm above the cube), so it pushes the cube, grasps badly and later drops it.

Anticipation alone does not predict the intended action better in the target (reach j2 rmse 1.12 versus 1.16, pre 0.99 versus 1.10): on a limit cycle the pending actions dominate. So the repair must lower the loop gain at the wobble frequency, with the velocity cut as support. The bias introduced by the cut is equivalent to only about 1.5 mrad (j2) to 8 mrad (j4) of joint offset, because K_q is large. The gripper loop latches: a7 rises from −0.06 to +0.33 as the fingers close, so its delay is not dangerous. A risk remains: slowing joints 1 and 3 changes v1 and v3, which a7 also reads, so the grasp trigger might stall. I test this with recorded training approach states, gripper open, velocities scaled by 1, 0.7, 0.4 and 0, checking whether a7 still crosses zero and the arm still descends.

```python
def grid(Wt,label):
    print('==',label)
    for k in (-4,0,3,6,10):
        row=[]
        for s in (1,.7,.4,0):
            o=np.array([trs[e,min(first[e]+k,499)] for e in range(100)]).astype(float)
            keep=np.abs(o[:,2]-trs[:,0+5,2])<.003
            o=o[keep]; o[:,56]=.03995;o[:,57]=-.03995;o[:,58:60]=0; o[:,31:38]*=s; o[:,38:45]*=s
            r=raw(Wt,o); cart=np.einsum('nij,nj->ni',Jz(o),np.clip(r[:,:7],-1,1))*8.7
            row.append('s%.1f a7 med %.2f p10 %.2f frac>0 %.2f vz %.2f vx %.2f'%(s,np.median(r[:,7]),np.percentile(r[:,7],10),(r[:,7]>0).mean(),cart[:,2].mean(),cart[:,0].mean()))
        print(' step from trigger %+d (n=%d, z eef-cube %.3f): '%(k,len(o),np.median(-o[:,9])),' | '.join(row))
A_=scale_rows(apply_lead(weights,P_cut),gv_(.45,.6,.85)); B_=scale_rows(apply_lead(weights,P_cut),gv_(.45,.7,.8)); C_=scale_rows(weights,gv_(.4,.6,.85))
grid(weights,'original'); grid(A_,'lead+cut wob .45 j1 .6 j3 .85'); grid(C_,'gains only wob .4 j1 .6 j3 .85')
# residual |a| distribution of arm outputs in the reach, to see how much convergence speed the wob joints need
r=raw(weights,trs.reshape(-1,60)).reshape(100,500,8)
for t in (5,10,20,30,50,70): print('train t',t,'|raw| mean per joint',np.abs(r[:,t,:7]).mean(0),'|a|>0.8 frac',(np.abs(r[:,t,:7])>.8).mean(0))
```