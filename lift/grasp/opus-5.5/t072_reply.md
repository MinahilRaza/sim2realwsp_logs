HYPOTHESIS: The target cube is about 3x heavier, so the policy's torque-like commands supply payload support sized for the light training cube (0.91 against the 2.52 mm/step-equivalent now needed). Held cubes sag and slip lower, and marginal grasps stall pressing the cube on the table. The gripper-closed payload feed-forward (Fix A) restores the training force balance.

The saved edit is verified to be exactly Fix A, with no other tensor touched. W2[1,3,5;191] and b2[1,3,5] each change by dff/2 = (-0.0232, +0.0133, +0.0110), and the gripper output is bit-identical on every recorded state in both environments. About 80% of recorded steps change in the arm action because about 80% of each episode is the held phase, where the feed-forward is intended to act. The approach phase is unchanged. As a last offline check of the predicted effect, I will estimate each successful episode's final cube height under Fix A in both environments. I will use its own late-hold command change divided by the measured whole-drop loop gain, per state, to confirm that the target margin above 0.84 m grows and the training holds stay sensible. I will also confirm that Fix A never reduces the upward command in the first 15 steps after any grasp closure. If target final heights rise by about 2.5-3 mm (minimum from 0.843 to about 0.846) and no closure window loses lift, the predicted effect is consistent.

```python
Wf=current_weights()
def pred_end(O,E,succ):
    out=[]
    for i in E:
        if not succ[i]: continue
        S=O[i,-100:]; du=(uz(policy_act(Wf,S))-uz(policy_act(Wor,S))).mean()*1e3
        sl=np.median(slope(Wor,S,'drop'))
        out.append((i,O[i,-1,2],O[i,-1,2]+du/sl/1000,du,sl))
    return np.array(out)
pt=pred_end(Otr,range(100),tr['success']); pg=pred_end(Otg,range(20),tg['success'])
for nm,p in [('train',pt),('target',pg)]:
    print(f"{nm}: cz_end now mean {p[:,1].mean():.4f} min {p[:,1].min():.4f} | predicted FixA mean {p[:,2].mean():.4f} min {p[:,2].min():.4f} | duz {p[:,3].mean():+.2f} loop slope med {np.median(p[:,4]):.2f}")
worst=[]
for nm,O,A,E in [('train',Otr,Atr,range(100)),('target',Otg,Atg,range(20))]:
    for i in E:
        X=O[i]; w_=X[:,56]-X[:,57]; c=grip_c(A[i,:,7])
        for tk in np.where((np.diff((w_<0.065).astype(int))==1))[0]:
            S=X[tk:tk+15]; d=(uz(policy_act(Wf,S))-uz(policy_act(Wor,S)))*1e3
            worst.append(d.min())
print("closure windows:",len(worst)," min duz over all closure steps %.3f mm/step, mean %.2f"%(np.min(worst),np.mean(worst)))
```