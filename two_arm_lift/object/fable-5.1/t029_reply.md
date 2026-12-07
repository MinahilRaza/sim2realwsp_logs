HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim level ~12 steps earlier than in training while the gripper is still over the pot wall, hook on it, and the arm wedges.

The recorded conventions are: eef_quat has x>0, eef_quat_site has w≥0 (robot0's FK quaternions already matched exactly; robot1's were sign-flipped). I will enforce these signs in the surrogate and redo the one-step and multi-step validation on training episodes; I expect the one-step action error to drop from 0.34 to well under 0.1 and the arcs to track within ~1-2 cm for 25-35 steps.

```python
def fix_sign(qt, comp):
    return -qt if qt[comp] < 0 else qt
def make_obs(static, q, v, vprev, fq, fqprev):
    o = np.zeros(119, dtype=np.float64); o[:13]=static[:13]
    for r in (0,1):
        T = fk_T(q[r], r); eef = (T@np.array([0,0,0.0965,1]))[:3]; Rm = Rot.from_matrix(T[:3,:3])
        hs = F['handle0_xpos'] if r==0 else F['handle1_xpos']; gs = F['gripper0_to_handle0'] if r==0 else F['gripper1_to_handle1']
        o[gs] = static[hs]-eef
        o[F[f'robot{r}_joint_pos']]=q[r]; o[F[f'robot{r}_joint_pos_cos']]=np.cos(q[r]); o[F[f'robot{r}_joint_pos_sin']]=np.sin(q[r])
        o[F[f'robot{r}_joint_vel']]=v[r]; o[F[f'robot{r}_joint_acc']]=0.65*(v[r]-vprev[r])/dt
        o[F[f'robot{r}_eef_pos']]=eef; o[F[f'robot{r}_eef_quat']]=fix_sign((Rm*Rz_eef).as_quat(),0); o[F[f'robot{r}_eef_quat_site']]=fix_sign((Rm*Rz_site).as_quat(),3)
        o[F[f'robot{r}_gripper_qpos']]=[fq[r],-fq[r]]; o[F[f'robot{r}_gripper_qvel']]=[0.88*(fq[r]-fqprev[r])/dt, -0.88*(fq[r]-fqprev[r])/dt]
    return o
E=[]; dA=[]
for e in range(0,100,3):
    for t in range(0,40):
        on = one_step(O_tr[e,t].astype(np.float64), A_tr[e,t]); E.append((on-O_tr[e,t+1])/std); dA.append(np.abs(act(on[None])[0]-A_tr[e,t+1]).mean())
E=np.array(E); dA=np.array(dA); rms=np.sqrt((E**2).mean(0)); order=np.argsort(-rms)[:8]
print('one-step mean |Δaction|', dA.mean(), ' (baseline: recorded-to-recorded consecutive action change', np.abs(A_tr[:,1:40]-A_tr[:,:39]).mean(),')')
for i in order: print(f'{i:3d} {names[i]:26s} rms normalised err {rms[i]:.3f}')
for e in [0,3,9,12,20,33]:
    Os, As = surrogate_rollout(Wd, O_tr[e,0].astype(np.float64), T=40)
    errs=[np.linalg.norm(Os[t,F['robot0_eef_pos']]-O_tr[e,t,F['robot0_eef_pos']]) for t in [5,10,15,20,25,30,35]]
    errs1=[np.linalg.norm(Os[t,F['robot1_eef_pos']]-O_tr[e,t,F['robot1_eef_pos']]) for t in [5,10,15,20,25,30,35]]
    print(f'ep {e}: eef0 err (mm) t=5..35: {np.round(np.array(errs)*1000,1)} | eef1: {np.round(np.array(errs1)*1000,1)}')
```