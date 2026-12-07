HYPOTHESIS: The target cube is larger and much heavier. While holding, the extra weight acts like a constant downward load equivalent to an action offset of about [0, −0.09, 0, +0.05, 0, +0.05, 0] on joints 1/3/5. The policy only counters it by sagging ~1 cm (its lift drive grows only as the cube gets lower), so the cube ends near or below the 0.84 m threshold. Secondary causes are approach collisions of the bigger cube with the open fingers and slow slip of the heavier cube through a gripper whose command wavers.

The coupled dynamics model fits both environments' free motion and training's held-cube motion with ~0 residual. In the target, the held-cube steps alone show a systematic residual (joint 1 +0.24, joint 3 −0.12, joint 5 −0.11 mrad/step). Its cancelling action projects onto the eef-z Jacobian as +0.069, which matches almost exactly the extra lift drive the policy already outputs in the target hold (0.088 − 0.020 = 0.068). That is consistent evidence for a constant extra weight. Next I will check how the gripper command acts (sign-based incremental vs. magnitude) by looking at free finger motion against a7. I will also check whether the held cube slips relative to the eef more in the target. Both matter for whether a stronger grip command is a justified second edit. A finger velocity that depends only on the sign of a7 would confirm the sign-based incremental controller I remember from robosuite (an assumption to verify). More downward slip of the cube relative to the eef in the target would confirm the grip-force issue.

```python
# gripper mechanism: free finger motion vs a7 (no contact): use early steps & open phase
for e in [0,4,2]:
    o=tr['obs'][e]; a=tr['actions'][e]
    print('ep',e,'a7[0:12]',a[0:12,7].round(2)); print('   q0[0:13]',o[0:13,56].round(4))
# In approach before contact, a7 varies in [-1,0]; does finger stay at 0.04 (target clipped) regardless of magnitude? check transitions where a7 changes sign
o=tr['obs'][2]; a=tr['actions'][2]
print('ep2 t80-92 a7',a[80:92,7].round(2)); print('   q0',o[80:93,56].round(4))
# slip: cube_z - eef_z drift during hold (from step 150 to end) per episode
def slip(D,nE):
    out=[]
    for e in range(nE):
        o=D['obs'][e]; m=(np.arange(500)>=150)&(o[:,2]>0.835)&(np.linalg.norm(o[:,7:10],axis=1)<0.03)
        if m.sum()<50: continue
        idx=np.where(m)[0]; rel=o[idx,9]
        out.append(np.polyfit(idx,rel,1)[0]*100)  # m per 100 steps
    return np.array(out)
st_=slip(tr,100); sg_=slip(tg,20)
print('slip rate (mm/100 steps, negative=cube moving down rel eef): train mean %.3f med %.3f ; target mean %.3f med %.3f'%(st_.mean()*1e3,np.median(st_)*1e3,sg_.mean()*1e3,np.median(sg_)*1e3))
# fraction of hold steps with a7<0 and longest negative runs
def negruns(D,nE):
    L=[]
    for e in range(nE):
        o=D['obs'][e]; a=D['actions'][e]; m=(np.arange(500)>=120)&(o[:,2]>0.835)
        neg=(a[:,7]<0)&m; run=0;mx=0
        for v in neg: run=run+1 if v else 0; mx=max(mx,run)
        L.append(mx)
    return np.array(L)
print('max consecutive a7<0 during hold train', np.percentile(negruns(tr,100),[50,90,100]), 'target', negruns(tg,20))
```