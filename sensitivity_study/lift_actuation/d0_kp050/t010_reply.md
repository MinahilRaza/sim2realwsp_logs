HYPOTHESIS: The joint controller stiffness is halved (kp about 25, critically damped), so for the same action the joint torque is halved; the joints stall with larger residual pose errors (against friction), the tilted gripper pose shifts the gripper command up so it closes about 5 mm too high, and the sqrt(2) slower arm then also sinks about 5 mm less while the fingers close.

Patching shows which state difference matters: substituting the training pose fields (eef_quat -0.048, eef_quat_site -0.044, gripper_to_cube -0.02, joint_pos -0.018, others about -0.02) into the target state moves a7 by about -0.14 in total (roughly 3 steps, 5 mm of descent), while the velocity fields average -0.01 to -0.08 and acceleration patching goes the other way (+0.07 to +0.12). The pose fields differ in the target by 0.06-0.21 sd (joints 4-6 and the orientation quaternion), which is what a halved stiffness with the same friction should leave behind: a larger stall error. A static argument gives the repair: the torque is kp*0.05*a, so doubling the arm rows of W2 and b2 restores the training torque for every unsaturated action and shrinks the stall error; the controller's own damping, however, is sqrt(2) lower. Before editing I check by a linear closed-loop analysis (finite-difference action sensitivities and data-fitted joint and observation maps; no rollout) whether a higher gain is stable: spectral radius of training (gain 1, kp 50) is the benchmark, against target with gain 1, 1.41, 2, and with the velocity input rescaled. I also measure the policy's own velocity feedback, which tells me how much damping a velocity rescale would add.

```python
def kpmodel(kp,dt=.05):
    w=np.sqrt(kp); E=np.exp(-w*dt)
    return dict(av=(1-w*dt)*E, ba=.05*kp*dt*E, pv=dt*E, pa=.05*(1-(1+w*dt)*E))
def fd_jac(Wd,o):   # finite-difference jacobian of action (raw, before clip) wrt raw obs at obs o
    from numpy import zeros
    base=policy_forward(Wd,o[None])[-1][0]
    J=zeros((8,60))
    for i in range(60):
        h=1e-3*sd_[i]; p=o.astype(float).copy(); p[i]+=h
        J[:,i]=(policy_forward(Wd,p[None])[-1][0]-base)/h
    return J
# obs-vs-q regression in pre-close descent (train, open gripper, relz 0.02..0.05), per episode-difference
def obsmap(d,C,lo,hi,eps):
    dX=[];dQ=[]
    for e in range(len(d['obs'])):
        o=d['obs'][e].astype(float); rz=o[:,47]-o[:,2]
        ks=[k for k in range(1,len(o)-1) if lo<rz[k]<hi and rz[k+1]>lo-.01 and rz[k+1]<hi+.01 and abs(o[k,56]-.0399)<.002]
        for k in ks:
            dX.append(o[k+1]-o[k]); dQ.append(o[k+1,10:17]-o[k,10:17])
    dX=np.array(dX);dQ=np.array(dQ)
    M=np.linalg.lstsq(dQ,dX,rcond=None)[0].T   # 60x7
    return M,len(dX)
M,nn=obsmap(tr,ctr,0.02,0.06,0.02); print('obs-vs-q regression samples',nn)
M[F['joint_pos']]=np.eye(7); M[F['cube_pos']]=0; M[F['cube_quat']]=0; M[F['joint_vel']]=0; M[F['joint_acc']]=0; M[F['gripper_qpos']]=0; M[F['gripper_qvel']]=0
def closed_loop(Wd,o,kp,kacc=None):
    m=kpmodel(kp); J=fd_jac(Wd,o)[:7]  # da/dobs
    Kq=J@M; Dv=J[:,iv]; Da=J[:,ia]
    n=7; I=np.eye(n); ca={50:2.80,25:1.31}[kp]; cv={50:-18.5,25:-11.9}[kp]
    # state (q,v,acc); a = Kq q + Dv v + Da acc
    A=np.zeros((21,21)); s=lambda i:slice(7*i,7*i+7)
    a=[Kq,Dv,Da]   # a depends on (q,v,acc)
    for i in range(3):
        A[s(0),s(i)]+=m['pa']*a[i]; A[s(1),s(i)]+=m['ba']*a[i]; 
    A[s(0),s(0)]+=I; A[s(0),s(1)]+=m['pv']*I
    A[s(1),s(1)]+=m['av']*I
    A[s(2),:]=ca*np.concatenate(a,1)+cv*A[s(1),:]
    return np.abs(np.linalg.eigvals(A)).max(), Kq, Dv
# velocity feedback of the policy itself at descent states
o_h=tr['obs'][0][int(ctr[0][0])-6].astype(float)
J=fd_jac(W,o_h); print('Dv diag (da_j/dv_j) at descent:',np.round(np.diag(J[:7][:,iv]),2))
W0c=mk(cal=True); 
for nm,e in (('descent seed0',o_h),('hold ep 5',tr['obs'][5][300].astype(float)),('hold ep 10',tr['obs'][10][300].astype(float)),('reach ep 5',tr['obs'][5][40].astype(float))):
    print(nm,'radius train %.4f'%closed_loop(W,e,50)[0], 'target(no edit) %.4f'%closed_loop(W,e,25)[0], 'gain1.41 %.4f'%closed_loop(mk(g=1.41),e,25)[0],'gain2 %.4f'%closed_loop(mk(g=2),e,25)[0],'gain2+velcal %.4f'%closed_loop(mk(cal=True,g=2),e,25)[0],'gain 1.41 + velcal %.4f'%closed_loop(mk(cal=True,g=1.41),e,25)[0])
```