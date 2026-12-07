HYPOTHESIS: the target environment delays all actions (arm and gripper) by 2 steps and roughly halves the arm stiffness; the policy, which reads the task phase/gripper timing from joint-velocity patterns, sees out-of-distribution (0.72×) velocities and closes prematurely; rescaling the velocity inputs by 1/0.72 restores in-distribution readings.

The gripper is delayed by the same 2 steps (finger motion follows the command with lag 2) but closes at the same rate once moving (≈0.0014 m/step), so the gripper itself is not faster; the pre-activation margins during holding (5th percentile −0.19) show a bias shift on a7 would cause spurious openings, so I reject that complementary edit. Remaining question before saving: does the delayed commit under the velocity rescale also occur with the hand better centred (the lateral error at commit was 0.017 m in the target vs 0.010 in training), which would improve grasp quality, or is a delay-compensating (anticipation) edit still needed? I will tabulate d_xy at the recorded vs new commit for the target episodes, and quantify how well a single linear map from joint velocity predicts the 2-step change of the relative carton position (feasibility of an anticipation edit).

```python
W_=cands2['vel1.39']
p7=np.clip(pre7(tg['obs'],W_),-1,1)
rows=[]
for e in range(20):
    c0=first_commit(tg['actions'][e]); c1=commit_from_pre(p7[e])
    f=lambda t: np.linalg.norm(tg['obs'][e,t,ep_pos][:2]-tg['obs'][e,t,mp][:2])
    rows.append((e,c0,round(float(f(c0)),3),c1,round(float(f(c1)),3)))
print('target (ep, rec commit, dxy, new commit, dxy):'); print(rows)
print('median dxy rec', np.median([r[2] for r in rows]), ' new', np.median([r[4] for r in rows]))
# feasibility of anticipation: predict 2-step change of milk_to_eef_pos from joint_vel (training, steps 20-150, carton static)
m2e=OBS_FIELDS['milk_to_eef_pos']
o=tr['obs']; dX=(o[:,22:152,m2e]-o[:,20:150,m2e]).reshape(-1,3); V=o[:,20:150,jv].reshape(-1,7)
Vb=np.hstack([V,np.ones((len(V),1))]); M,_,_,_=np.linalg.lstsq(Vb,dX,rcond=None); pred=Vb@M
r2=1-((dX-pred)**2).sum(0)/((dX-dX.mean(0))**2).sum(0); print('R2 of linear map joint_vel -> 2-step change of milk_to_eef_pos (train):', np.round(r2,3))
o=tg['obs']; dX2=(o[:,22:152,m2e]-o[:,20:150,m2e]).reshape(-1,3); V2=np.hstack([o[:,20:150,jv].reshape(-1,7),np.ones((20*130,1))]); pred2=V2@M
print('same map applied to target R2:', np.round(1-((dX2-pred2)**2).sum(0)/((dX2-dX2.mean(0))**2).sum(0),3))
# how large is the 2-step change relative to the position scale? 
print('typical |2-step change| of milk_to_eef_pos (train):', np.round(np.abs(dX).mean(0),4), ' normalisation std:', np.round(np.sqrt(NORM['obs_var'][m2e]),3))
```