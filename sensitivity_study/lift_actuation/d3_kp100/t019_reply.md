HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the high-gain feedback directions of the policy into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command open.

The gripper check settles the choice of descent speed. A closed stationary hand keeps a close command below zoff −0.004, while the open hand crosses at −0.007, so only about 3.5 mm of descent during closing is needed. At 2.18 mm/step and 9 steps (3 delay + 6 closing), a slow ratio of 0.6-0.67 gives 12-13 mm, close to the 6-step training travel. I will save the candidate with Kc=10 for joints 0, 2, 4, 5, 6, joint 1 at 0.65 and joint 3 at 0.55. Before saving, the stated offline check is that it must have zero unstable states at d=3 and at 1.3x gain in all recorded sets. The gripper row must be unchanged, and the action on recorded target states must lose its oscillation amplitude on joints 0, 2, 4, 6 but keep its descent commands on joints 1 and 3. I will save it, verify it, and write the notes.

```python
import json, os
S=Sv(10,.65); S[3]=.55; M=np.diag(S); print('S',S.round(3))
for s,(ob,h_) in sets.items():
    r=radii(ob,h_,M,3); 
    Kq,Kv,Ka=gains(Wo,ob,h_); o_=policy_forward(Wo,ob)[5]; r13=[]
    for i in range(len(ob)):
        P=1.3*M.copy(); P[np.abs(M@o_[i,:7])>1]=0; ev=np.linalg.eigvals(loopmat(P@Kq[i,:7],P@Kv[i,:7],P@Ka[i,:7],3)); per=np.where(np.abs(np.angle(ev))>1e-3,2*np.pi/np.maximum(np.abs(np.angle(ev)),1e-9),1e9); m=per<60; r13.append(np.abs(ev[m]).max() if m.any() else 0.)
    print('%-20s d3 med %.3f p95 %.3f unst %.3f | 1.3x unst %.3f'%(s,np.median(r),np.percentile(r,95),(r>1.005).mean(),(np.array(r13)>1.005).mean()))
for k in ('reach45','near70','desc82'): print(k,'slow ratio %.2f'%slowM(k,M),end=' ')
W2=load_original('W2').copy(); b2=load_original('b2').copy()
W2[:7]*=S[:,None].astype(W2.dtype); b2[:7]*=S.astype(b2.dtype)
print(save_edit('W2',W2)); print(save_edit('b2',b2)); print(edited())
Wn=current_weights(); 
d=np.abs(policy_forward(Wn,T['obs'][:5].reshape(-1,60))[5][:,7]-policy_forward(Wo,T['obs'][:5].reshape(-1,60))[5][:,7]).max(); print('\ngripper row max diff',d)
# offline check on recorded target obs: std of 1-step action change and mean action, per joint, by phase, oscillating part
for nm,a_,b_ in [('tgt reach 10-60',10,60),('tgt 60-110',60,110),('tgt 150-450',150,450)]:
    ob=oG[:,a_:b_].reshape(-1,60); a0=np.clip(policy_forward(Wo,ob)[5],-1,1); a1=np.clip(policy_forward(Wn,ob)[5],-1,1)
    print(nm,'std orig',a0.std(0).round(2)[:7],'new',a1.std(0).round(2)[:7]); print('      mean orig',a0.mean(0).round(2)[:7],'new',a1.mean(0).round(2)[:7])
notes="""# notes
Diagnosis: TARGET = all 8 actions executed with exactly 3 control steps delay (0.15s). Evidence: v[t+1] fits a[t-3] (coefs .0878), all 20 eps; impedance model kp50/kd crit. Training env d=0. Kq per rad (diag) 48 8 82 21 40 28 60 -> loop unstable at d=3 (radius 1.13-1.3, period 10-16; measured 13-17). Gripper command opens for 3+ steps runs in hold (train 1). Failures: drops/shallow grasps from oscillation.
Lead (velocity anticipation in W0) makes it worse (tested). Uniform 0.25 stable but slow (.25), uniform .37 not.
Edit v1 (saved): W2 rows 0-6 and b2 *= S = [.21,.65,.12,.55,.25,.36,.17] (dead-time rule Kc=10/rad; j1,j3 descent). gripper row unchanged.
"""
open('/work/notes.md','w').write(notes); import shutil; shutil.copytree('/work/edited','/work/best_1',dirs_exist_ok=True); print(os.listdir('/work/best_1'))
```