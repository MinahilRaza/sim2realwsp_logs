HYPOTHESIS: The target cube is larger and much heavier. Its unanticipated weight makes the policy's proportional height feedback sag ~0.9 cm during the carry, leaving the cube near or below the 0.84 m threshold. The fix is to supply the missing anticipatory torque through the network's own "carrying" representation.

h1 unit 218 is a strong carry detector: −0.54 during approach and on-table grasping in training, +0.975 (sd 0.075) while carrying, and +0.93 in target carry. But it is also high (0.87) when the gripper is closed on nothing away from the cube, and it reaches +0.07 in target on-table grasping. So it may partly encode "gripper closed" rather than "cube carried". Before using it as a gate I need to know what it reads. Next I will run counterfactual forward passes on carry states and on approach states. On carry states I will lower cube_z (and gripper_to_cube) to table level, open the finger readings, or remove joint velocities. On approach states I will close the finger readings. I will measure the effect on unit 218 and the other top units. If 218 drops only when the finger readings open, it is a "gripper closed" unit. If it drops when the cube is put back on the table, it encodes "cube lifted", which is a better gate for weight compensation.

```python
units=[218,168,13,17,205,143,58,193]
def h1_of(X): return np.asarray(policy_forward(W,X)[4])
rng=np.random.default_rng(0)
Ct=tr['obs'].reshape(-1,60)[pt==2]; Ct=Ct[rng.choice(len(Ct),3000,replace=False)]
At=tr['obs'].reshape(-1,60)[pt==0]; At=At[rng.choice(len(At),3000,replace=False)]
Et=tr['obs'].reshape(-1,60)[pt==3]
def cf_carry(X,kind):
    X=X.copy()
    if kind=='cube_on_table': X[:,2]=0.821; X[:,7:10]=X[:,0:3]-X[:,45:48]
    if kind=='cube_and_eef_down': dz=X[:,2]-0.821; X[:,2]-=dz; X[:,47]-=dz
    if kind=='fingers_open': X[:,56]=0.04; X[:,57]=-0.04
    if kind=='fingers_closed0': X[:,56]=0.0; X[:,57]=0.0
    if kind=='no_vel': X[:,31:45]=0
    if kind=='cube_far': X[:,0:2]+=0.06; X[:,7:9]+=0.06
    return X
rows=[]
for nm,X0 in [('carry',Ct),('approach',At),('empty',Et)]:
    base=h1_of(X0)[:,units].mean(0)
    rows.append(dict(set=nm,cf='base',**{f'u{u}':v for u,v in zip(units,base)}))
    for k in ['cube_on_table','cube_and_eef_down','fingers_open','fingers_closed0','no_vel','cube_far']:
        hv=h1_of(cf_carry(X0,k))[:,units].mean(0)
        rows.append(dict(set=nm,cf=k,**{f'u{u}':v for u,v in zip(units,hv)}))
print(pd.DataFrame(rows).round(3).to_string())
```