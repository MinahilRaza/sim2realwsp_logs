HYPOTHESIS: The target cube is roughly 3× heavier. It slides lower in the fingers, which the policy's gripper-height loop does not see, and it creates hold/lift states (cube low relative to the grip, wider fingers) where the policy's lift drive is weak. Marginal grasps therefore stall below 0.84 m or end with little margin.

A correction to my earlier reading of ep 6: averaged over t=150-239, the policy's vertical command is +2.6 mm/step upward, about the normal target hold level. The "+0.5 on joint 1" I saw came from sampling every 6th step, which suggests the actions alternate step to step (chatter). Ep 6 stalls because its states are unusual: the cube sits 1.1 cm below the grip site (vs 0.75 cm above in the training twin), the fingers are wider, and the cube is low. Swapping in the training-hold values of cube_pos, gripper_to_cube_pos or gripper_qpos each raises the lift command by +9 to +11 mm/step. I will now look at consecutive steps to confirm the chatter and see which action dimensions alternate. I will also check whether chatter is more frequent in the target than in training holds; chatter is a sign that the heavier load pushes the policy into a high-gain, unstable regime.

```python
print('ep6 target consecutive t=150..170 a1:', Atg[6,150:170,1].round(2))
print('ep6 target consecutive t=150..170 a2:', Atg[6,150:170,2].round(2))
print('ep6 target consecutive t=150..170 a7:', Atg[6,150:170,7].round(2))
print('ep6 train consecutive t=150..170 a1:', Atr[6,150:170,1].round(2))
def chatter(A, O, n):
    res=[]
    for i in range(n):
        m=O[i,200:,2]>0.835
        if m.sum()<50: res.append(np.full(8,np.nan)); continue
        d=np.abs(np.diff(A[i,200:],axis=0))[m[1:]]
        res.append(d.mean(0))
    return np.array(res)
ct=chatter(Atr,Otr,100); cg=chatter(Otg*0+Atg if False else Atg,Otg,20)
print('mean |a_t - a_t-1| in hold, train', np.nanmean(ct,0).round(3)); print('target', np.nanmean(cg,0).round(3))
print('matched first20 train', np.nanmean(ct[:20],0).round(3))
```