HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim level ~12 steps earlier than in training while the gripper is still over the pot wall, hook on it, and the arm wedges.

The quaternion conventions are fixed offsets (Rz(−0.786) for eef_quat, Rz(−2.357) for eef_quat_site, spread 1e-4), so I can reproduce them exactly from FK. The recorded joint accelerations correlate with Δv/dt (0.9-0.998) but with varying magnitude, suggesting they are instantaneous accelerations at the sampling instant; I will test the model-implied instantaneous acceleration (50·e − 2√50·v at the end of the step). For the fingers I will fit a small linear lag model (Δq on action and position) from the free-finger phase — a data model, not a policy fit — since the fingers only weakly influence the arm actions. With these pieces I assemble the surrogate and validate it by re-simulating training episodes from their recorded initial state and comparing eef arcs to the recorded ones; agreement within ~1 cm over the first 25 steps would make it usable for comparing edits.

```python
# instantaneous acc at end of step from model
accs=[]; preds=[]
for e in range(0,100,7):
    for t in range(1,25):
        for r in (0,1):
            qs=F[f'robot{r}_joint_pos']; vs=F[f'robot{r}_joint_vel']; acs=F[f'robot{r}_joint_acc']; a=A_tr[e,t,(0 if r==0 else 8):(7 if r==0 else 15)]
            q=O_tr[e,t,qs]; v=O_tr[e,t,vs]; q_des=q+0.05*a; qn=O_tr[e,t+1,qs]; vn=O_tr[e,t+1,vs]
            preds.append(50*(q_des-qn)-kd*vn); accs.append(O_tr[e,t+1,acs])
accs=np.array(accs); preds=np.array(preds)
print('instantaneous-acc model: corr per joint', [np.round(np.corrcoef(preds[:,j],accs[:,j])[0,1],3) for j in range(7)])
print('RMS err', np.round(np.sqrt(((preds-accs)**2).mean(0)),3), 'RMS acc', np.round(np.sqrt((accs**2).mean(0)),3))
# finger model: dq1 = c0 + c1*a + c2*q1 (free phase)
X=[]; Y=[]
for e in range(100):
    for t in range(0,30):
        for r in (0,1):
            gs=F[f'robot{r}_gripper_qpos']; a=A_tr[e,t,7 if r==0 else 15]
            q1=O_tr[e,t,gs][0]; q2=O_tr[e,t,gs][1]; n1=O_tr[e,t+1,gs][0]; n2=O_tr[e,t+1,gs][1]
            X.append([1,a,q1]); Y.append(n1-q1); X.append([1,a,-q2]); Y.append(-(n2-q2))
X=np.array(X); Y=np.array(Y); c,res,_,_=np.linalg.lstsq(X,Y,rcond=None); print('finger dq model coef [c0, c_a, c_q]', np.round(c,5), 'R2', 1-((Y-X@c)**2).mean()/Y.var())
# finger qvel convention
gv=O_tr[0,1:40,F['robot0_gripper_qvel']][:,0]; gq=O_tr[0,:40,F['robot0_gripper_qpos']][:,0]
print('qvel vs dq/dt corr', np.corrcoef(gv, (gq[1:]-gq[:-1])/dt)[0,1], 'ratio median', np.median(gv/((gq[1:]-gq[:-1])/dt+1e-9)))
```