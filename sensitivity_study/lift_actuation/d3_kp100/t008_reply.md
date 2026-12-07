HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the over-gained joint loops (0, 2, 4, 6, with Kq 40-80 per rad) into a 10-16 step limit cycle. The descent joints 1 and 3 run almost open loop at saturation and do not need to be slowed.

Per-joint detuning uses the dead-time rule Kc = 1/(0.161·2θ) = 13 per rad. It brings the median d=3 radius from about 1.19 to about 0.98 and preserves about 80% of the slow approach speed, whereas a uniform scale of 0.37 keeps only 37%. Adding velocity lead on all joints makes things worse. Descent is carried by joints 1 and 3 at about 0.95 of full speed, so a 3-step delay also means about 7 mm of stale descent at the cube. I will now look at the contact and grasp transition in training (pre-clip actions, gripper, heights) and at the first grasp in the target, to decide whether the approach needs separate anticipation. If the lowest eef height in the target is clearly lower than in training, or the gripper closes late, then yes.

```python
X=T['obs'][succ]; 
tg=np.array([first((X[e,:,56]-X[e,:,57])<0.06) if ((X[e,:,56]-X[e,:,57])<0.06).any() else -1 for e in range(len(succ))]); print('train t(width<.06)',tg)
OUT=policy_forward(Wo,X.reshape(-1,60))[5].reshape(len(succ),500,8)
print('aligned on grasp time: rel t, mean preclip out, eef-cube z, eefz, width, mean v joint1,3,5')
for k in range(-24,40,3):
    tt=tg+k; ii=np.arange(len(succ)); ob=X[ii,tt]
    print('%4d'%k,OUT[ii,tt].mean(0).round(2),'zoff %.3f eefz %.3f w %.3f cz %.3f'%(ob[:,9].mean(),ob[:,47].mean(),(ob[:,56]-ob[:,57]).mean(),ob[:,2].mean()),'v',ob[:,[32,34,36]].mean(0).round(3), 'grip out std %.2f'%OUT[ii,tt,7].std())
tmin=lambda o:np.array([o[e,:130,47].min() for e in range(len(o))])
print('train min eefz(first 130)',np.percentile(tmin(T['obs']),[0,10,50,90]).round(4),'target',np.percentile(tmin(oG),[0,10,50,90]).round(4))
wG=oG[:,:,56]-oG[:,:,57]
for e in range(20):
    tt=first(wG[e]<0.06); print('tgt seed',sg[e],'succ',int(G['success'][e]),'t(w<.06)',tt,'zoff %.3f xy %.3f %.3f eefz %.3f'%(oG[e,tt,9],oG[e,tt,7],oG[e,tt,8],oG[e,tt,47]), 'min eefz %.4f'%oG[e,:130,47].min())
i=np.where(tg>0)[0]; ob=X[i,tg[i]]; print('train zoff at w<.06: mean %.3f sd %.3f ; xy abs mean %.3f %.3f'%(ob[:,9].mean(),ob[:,9].std(),np.abs(ob[:,7]).mean(),np.abs(ob[:,8]).mean()))
```