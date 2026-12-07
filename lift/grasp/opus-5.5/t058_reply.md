HYPOTHESIS: The target cube is about 3x heavier. Its weight is not covered by the policy's torque-like hold command, so the arm sags, and with grip force saturated the cube creeps or slips in the grasp. Diagonal grasps slip out entirely, and near-threshold final heights become likely because the policy regulates gripper height and is blind to the cube sliding down.

The dynamic-load trigger is refuted. The largest pitch-joint accelerations in the 6 steps before falls (0.4-1.65 rad/s² in the target, 0.6-1.6 in training) are at or below those of random 6-step windows during stable holds (median 1.45-1.51). So damping the acceleration-feedback pathway has no evidential basis, and the slip-outs of diagonal grasps are quasi-static friction failures I cannot fix through grip force or wrist alignment. What the weights can still address is the load-related height margin: two of the 17 target successes ended with the cube below 0.845, only 5 mm from failing. I will examine every target success's final height, its lift-off time, and its creep rate (change of cube-to-gripper offset over the last 300 steps), alongside training. This shows whether the low finishers are slow-creep cases (made worse by the heavier cube, and fixable by payload support and/or cube-height feedback) or just late re-grasps. If creep in target holds is about 3x faster and the low finishers creep most, the hold phase is a genuine target-specific risk for the 200 unseen episodes.

```python
rows=[]
for nm,O,E,succ in [('tr',Otr,range(100),tr['success']),('tg',Otg,range(20),tg['success'])]:
    for i in E:
        X=O[i]; cz=X[:,2]; ez=X[:,47]; off=cz-ez
        iv=[iv_ for iv_ in intervals(cz>0.835) if iv_[1]==500]
        if not iv: continue
        t0_=iv[0][0]
        if 500-t0_<60: continue
        a_=t0_+30
        creep=(off[-1]-off[a_])/(500-a_)*400*1e3  # mm per 400 steps
        rows.append((nm,i,t0_,cz[-1],ez[-1],off[a_],creep,relyaw_series(X)[a_]))
F=pd.DataFrame(rows,columns=['env','ep','tlift','cz_end','ez_end','off_start','creep_mm400','relyaw'])
print(F[F.env=='tg'].round(4).to_string())
print(F.groupby('env')[['cz_end','ez_end','off_start','creep_mm400']].describe().T.round(4).to_string())
print("train eps with cz_end<0.85:", F[(F.env=='tr')&(F.cz_end<0.85)][['ep','cz_end','creep_mm400','relyaw','tlift']].round(3).values.tolist())
```