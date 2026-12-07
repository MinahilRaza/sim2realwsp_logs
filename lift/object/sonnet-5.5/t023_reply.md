HYPOTHESIS: the larger target cube is heavier (about 0.044 kg more) and slips, so the arm sags after the lift. The policy partly compensates through its own feedback, but too slowly. The input-reading changes (cube z, gripper-to-cube z, width) shift the commanded vertical motion by less than 1 mm/step, so they will not fix the sag on their own.

The input shifts move the commanded vertical motion by under 1 mm/step, while the target commands about 1.5 mm/step more upward than training anyway (2.46 vs 0.92). The target joint-action offset in the hold phase (joint 2: -0.09) is also close to the weight of the extra cube mass (about 0.044 kg), which is consistent with the heavier-cube explanation. To compare the sizes, I need the policy's position gain: how much its commanded vertical motion changes per mm of hand height when the arm moves up with the cube. I'll compute that with a Jacobian-based shift of the observations. I'll also check the payload explanation: compare the target-minus-train mean joint actions with the pattern J_z·(Δm·g/2.5).

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=3, suppress=True)
# 1. payload check: target-train mean joint action in sag/hold window vs J_z pattern
def mean_act(O): return policy_act(W,O)[:,:7].mean(0)   # policy-predicted not needed; use recorded actions instead
def rec_actions(o,a,eps,lo,hi):
    rows=[]
    for e in eps:
        w=o[e,:,56]-o[e,:,57]; tc=40+np.argmax(w[40:]<0.07)
        rows.append(a[e,tc+lo:tc+hi,:7])
    return np.concatenate(rows)
A_tr_ = rec_actions(o_tr,a_tr,good_tr,40,200); A_tg_ = rec_actions(o_tg,a_tg,good_tg,40,200)
dA = A_tg_.mean(0)-A_tr_.mean(0)
qh = np.mean([o_tg[e,300,10:17] for e in good_tg],0)
Jz = jac(qh)[2]
print('mean joint action diff (target-train) hold:', dA)
print('J_z at hold config                         :', Jz)
dm = 0.044
print('predicted dm*g/2.5*J_z (dm=0.044kg)        :', dm*9.81/2.5*Jz)
print('corr between dA and J_z: %.3f ; LS scale dm_est=%.4f kg'%(np.corrcoef(dA,Jz)[0,1], (dA@Jz)/(Jz@Jz)*2.5/9.81))
# 2. position gain: shift hand up by dz with cube, via damped pseudo-inverse on joint pos; update joint_pos, cos, sin, eef_pos, cube_pos
def lift_obs(O, dz):
    O2=O.copy()
    for i in range(len(O)):
        q=O[i,10:17]; J=jac(q)
        dq = np.linalg.pinv(J[:3],rcond=1e-3)@np.array([0,0,dz])
        q2=q+dq
        O2[i,10:17]=q2; O2[i,17:24]=np.cos(q2); O2[i,24:31]=np.sin(q2)
        O2[i,45:48]+=np.array([0,0,dz]); O2[i,0:3]+=np.array([0,0,dz])
    return O2
sub = Otg[::7]
b = cmd_xyz(W, sub)[0]
for dz in [0.003,0.006,-0.006]:
    c = cmd_xyz(W, lift_obs(sub,dz))[0]
    print('dz=%+.3f: d commanded (x,y,z) mm/step'%dz, c-b, ' => dz_cmd/dz = %.1f per m (mm/step per mm: %.2f)'%((c-b)[2]/dz/1000*1000/1000*1000, (c-b)[2]/(dz*1000)))
```