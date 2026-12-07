HYPOTHESIS: In the target environment robot0's gripper set-point slews at half rate (0.1 instead of 0.2 per step); the policy's lift is not properly gated on robot0's fingers having closed, so in target the arms start rising while robot0's command is only at +0.1…+0.9 (always +1.0 in training), giving a poor or missed grasp of handle0 that later slips and makes robot0 re-open.

The timing table is clear: in every training twin robot0's arm starts rising 4-6 steps after its close command saturates (c0 at rise = 1.0 in 20/20), whereas in target the rise often starts with the fingers still wide (c0 = 0.1-0.3 and gap 42-58 mm in seeds 2, 7, 9, 56, 79), at nearly the same step as in training. In other target episodes (0, 1, 4) the rise is delayed along with the fingers, so some gating exists but it is incomplete. To localize this I need a scalar "commanded lift" per robot. I will fit a data model of the eef height change as a linear function of joint displacement near the grasp pose (a Jacobian row for z, fitted by least squares on recorded data, not on policy weights), so that J_z·(0.05·a) gives the commanded vertical motion. Then I can test counterfactually which inputs (robot0 finger positions, finger velocities, robot1 fingers, handle offsets) switch that command on.

```python
from numpy.linalg import lstsq
def fit_Jz(O, js, zidx, tlo=30, thi=120):
    dq = (O[:,tlo+1:thi+1,js]-O[:,tlo:thi,js]).reshape(-1,7)
    dz = (O[:,tlo+1:thi+1,zidx]-O[:,tlo:thi,zidx]).reshape(-1)
    J,_,_,_ = lstsq(dq,dz,rcond=None)
    pred=dq@J; r2=1-((dz-pred)**2).sum()/((dz-dz.mean())**2).sum()
    return J,r2
Jz0,r20 = fit_Jz(obs_tr, fields['robot0_joint_pos'], 56)
Jz1,r21 = fit_Jz(obs_tr, fields['robot1_joint_pos'], 106)
print('Jz0',Jz0,'R2',r20); print('Jz1',Jz1,'R2',r21)
# check same model on target data
def r2on(O,J,js,zidx,tlo=30,thi=120):
    dq = (O[:,tlo+1:thi+1,js]-O[:,tlo:thi,js]).reshape(-1,7); dz=(O[:,tlo+1:thi+1,zidx]-O[:,tlo:thi,zidx]).reshape(-1)
    return 1-((dz-dq@J)**2).sum()/((dz-dz.mean())**2).sum()
print('target R2', r2on(obs_tg,Jz0,fields['robot0_joint_pos'],56), r2on(obs_tg,Jz1,fields['robot1_joint_pos'],106))
def liftcmd(A):  # commanded dz per step (m) for each robot
    return 0.05*(A[...,0:7]@Jz0), 0.05*(A[...,8:15]@Jz1)
l0_tr,l1_tr = liftcmd(act_tr); l0_tg,l1_tg=liftcmd(act_tg)
# average lift command aligned to full0 (train) 
succ_tr = tr['success'].astype(bool)
def aligned(x, t0s, lo=-15, hi=25):
    out=[]
    for e,t0 in enumerate(t0s):
        if t0+lo>=0 and t0+hi<500 and t0>0: out.append(x[e,t0+lo:t0+hi])
    return np.array(out)
full0_tr=np.array([first_true(c0_tr[e]>=0.999) for e in range(100)]); full1_tr=np.array([first_true(c1_tr[e]>=0.999) for e in range(100)])
full0_tg=np.array([first_true(c0_tg[e]>=0.999) for e in range(20)]); full1_tg=np.array([first_true(c1_tg[e]>=0.999) for e in range(20)])
m=aligned(l0_tr*1000, full0_tr).mean(0); print('train: lift cmd r0 (mm/step) aligned to full0, offsets -15..24\n', m.round(2))
m=aligned(l0_tg*1000, full0_tg).mean(0); print('target: lift cmd r0 aligned to full0\n', m.round(2))
m=aligned(l1_tr*1000, full1_tr).mean(0); print('train: lift cmd r1 aligned to full1\n', m.round(2))
m=aligned(l1_tg*1000, full1_tg).mean(0); print('target: lift cmd r1 aligned to full1\n', m.round(2))
```