HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the high-gain feedback directions of the policy into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command open.

The saved edit v1 fails the check I stated beforehand. I required zero unstable states at 1.3x gain in all seven sets. Calm hold has 29% unstable and train grasp/lift has 0.2%, although every set passes at 1.0x. I am keeping that criterion, so v1 is not accepted as final. The block also saved v1 before I could read the check, so I will not do that again. My earlier "stable at 1.3x" statement came from a table that had no calm-hold states. Calm hold is where the arm should sit once the oscillation is gone, so it is the set that matters most. A likely reason is that I measured Kq for the dead-time rule on dithering training states, where the tanh units average the gain down, so the rule was fed gains that are too low. I will remeasure Kq on calm states and find which joints drive the weakest calm-hold mode before changing anything. If calm gains are clearly higher, the same rule at the same Kc=10 gives the correction; if not, my explanation is wrong and the mode shape should say what is. For the record, I have so far compared about 20 scale, lead and SVD variants by this analysis, choosing by hand, and the 0.65/0.55 values for joints 1 and 3 are a judgement between two arguments and not a direct output of the rule.

```python
Kcalm={}
for nm,ts,h_ in [('calm reach',(30,60,80),False),('calm hold',(150,250,350,450),True)]:
    ob=np.concatenate([calm(e,t,1.,4,h_) for e in succ for t in ts]); Kcalm[nm]=gains(Wo,ob,h_)
    kd=np.abs(np.diagonal(Kcalm[nm][0][:,:7],axis1=1,axis2=2)); kvd=np.diagonal(Kcalm[nm][1][:,:7],axis1=1,axis2=2)
    print(nm,'n',len(ob),'\n  |Kq_jj| calm mean',kd.mean(0).round(1),'p90',np.percentile(kd,90,axis=0).round(1),'\n  ratio to the dithered Kd used in the rule',(kd.mean(0)/Kd).round(2),'\n  Kv_jj',kvd.mean(0).round(1))
print('dithered Kd used',Kd.round(1))
# dithered hold vs calm hold at the SAME times, to isolate the averaging effect
ob_d=np.concatenate([T['obs'][e,t:t+1] for e in succ for t in (150,250,350,450)]); kd_d=np.abs(np.diagonal(gains(Wo,ob_d,True)[0][:,:7],axis1=1,axis2=2))
print('same times dithered hold |Kq_jj|',kd_d.mean(0).round(1))
# weakest calm-hold mode under v1 at d=3: period, joint participation (controllable part of the eigenvector, and left-right participation)
ob,h_=sets['train calm hold']; Kq,Kv,Ka=gains(Wo,ob,h_); P=M; part=[];pers=[];rr=[]
for i in range(len(ob)):
    A=loopmat(P@Kq[i,:7],P@Kv[i,:7],P@Ka[i,:7],3); ev,V=np.linalg.eig(A); L=np.linalg.inv(V)
    per=np.where(np.abs(np.angle(ev))>1e-3,2*np.pi/np.maximum(np.abs(np.angle(ev)),1e-9),1e9); cand_=np.where(per<60)[0]; j=cand_[np.argmax(np.abs(ev[cand_]))]
    p_=np.abs(V[:,j]*L[j]); pj=np.array([p_[[m for m in range(len(p_)) if m%7==q]].sum() for q in range(7)]); part.append(pj/pj.sum()); pers.append(per[j]); rr.append(abs(ev[j]))
part=np.array(part); print('v1 calm hold weakest mode: radius med %.3f, period med %.1f (p10 %.1f p90 %.1f)'%(np.median(rr),np.median(pers),*np.percentile(pers,[10,90])),'\n  joint participation mean',part.mean(0).round(2),'\n  in the least stable 25%%: %s'%part[np.argsort(rr)[-24:]].mean(0).round(2))
```