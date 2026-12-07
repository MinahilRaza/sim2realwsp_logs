HYPOTHESIS: the policy's dynamic channels carry real information for its slow behaviour, so the loop gain has to be reduced selectively: remove the fast chatter component the delayed loop turns into a limit cycle, and keep the slow component. A uniform down-scaling of the velocity and acceleration inputs is not safe.

The last test showed this clearly. Scaling v and acc by 0.5 changes the slow (5-step-average) a7 action a lot: sign agreement drops to 0.59 and the slow arm action changes by 0.20. So velocity carries information the policy needs. Scaling only acc by 0.3 changes the slow part much less (arm 0.12, a7 0.22 against 0.31/0.71 when both are cut) while still cutting the fast oscillation. Since acc = 20 (v_t - v_{t-1}), the quantity v - 0.025·acc is exactly the 2-step average velocity. It removes the period-2 component without losing slow velocity information. I will build a general input-remapping helper (W0 and b0 only, exact for any affine map of raw observations) and test candidates that make the network read the 2-step-average velocity and a reduced acc. For each candidate I report the slow-component agreement on training observations and the local loop spectral radius for the target plant at oscillating target states. A good candidate keeps the slow component but gets that radius below 1.

```python
import numpy as np
def remap_inputs(Rm, r, W_in=None):
    """Network reads obs' = Rm @ obs + r (raw units). Exact for the first layer: W0' = W0 diag(1/s) Rm diag(s), b0' = b0 + W0 diag(1/s)(Rm m + r - m)."""
    Wn={k:v.copy() for k,v in (W_in or current_weights()).items()}
    W0=Wn['W0']; b0=Wn['b0']
    D=np.diag(OBS_STD); Di=np.diag(1.0/OBS_STD)
    Wn['W0']=W0 @ Di @ Rm @ D
    Wn['b0']=b0 + W0 @ (Di @ (Rm @ OBS_MEAN + r - OBS_MEAN))
    return Wn
def dyn_map(v_avg=0.0, sv=1.0, sa=1.0, sg=1.0, vg_avg=0.0):
    """v' = sv*(v - v_avg*0.05*acc/2 ...). v_avg=1 -> 2-step average velocity v - 0.025*acc ; acc' = sa*acc ; gripper qvel' = sg*qvel"""
    Rm=np.eye(64)
    for j in range(7):
        iv=35+j; ia=42+j
        Rm[iv,iv]=sv; Rm[iv,ia]=-sv*v_avg*0.025
        Rm[ia,ia]=sa
    for i in (62,63): Rm[i,i]=sg
    return Rm, np.zeros(64)
# sanity: identity remap reproduces policy exactly
Wid=remap_inputs(*dyn_map())
print('identity remap max action diff:', np.abs(policy_act(Wid,Otr20.reshape(-1,64))-P0.reshape(-1,8)).max())

# oscillating target states for loop analysis
def loop_rho_stats(Wd, eps_list, tsteps, plant):
    rs=[]
    for ep in eps_list:
        for t in tsteps:
            o=O_tg[ep,t]
            Jv_l=local_jac(Wd,o,list(range(35,42)),0.01)[:7]; Ja_l=local_jac(Wd,o,list(range(42,49)),0.1)[:7]
            rs.append(sr(Jv_l,Ja_l,plant)[0])
    rs=np.array(rs); return rs.mean(), np.median(rs), (rs>1).mean()
eps_l=[3,4,6,7,8,12,17]; tst=list(range(30,100,7))
cands={'orig':(0,1,1,1),'avgv':(1,1,1,1),'avgv, acc x0.5':(1,1,.5,1),'avgv, acc x0.3':(1,1,.3,1),'avgv, acc x0':(1,1,0,1),'acc x0.3':(0,1,.3,1),'avgv, v x0.7, acc x.3':(1,.7,.3,1)}
print(' config                  slow arm  slow a7  a7 sign | osc arm/a7 | target-plant loop radius: mean, median, frac>1')
for nm,(va,sv_,sa_,sg_) in cands.items():
    Wc=remap_inputs(*dyn_map(va,sv_,sa_,sg_))
    P=policy_act(Wc,Otr20.reshape(-1,64)).reshape(100,250,8); L=lf(P)
    st=loop_rho_stats(Wc,eps_l,tst,P_tg)
    print(f' {nm:22s} {np.abs(L[:,:,:7]-L0[:,:,:7]).mean():.3f}    {np.abs(L[:,:,7]-L0[:,:,7]).mean():.3f}   {(np.sign(L[:,:,7])==np.sign(L0[:,:,7])).mean():.3f}  | {osc_power(P,5,dims=range(7)):.3f}/{osc_power(P,5,dims=[7]):.3f} | {st[0]:.2f} {st[1]:.2f} {st[2]:.2f}')
```