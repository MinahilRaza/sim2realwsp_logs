HYPOTHESIS: The carton is about 3.6 cm shorter (top at about 0.925 m instead of 0.961 m). The policy times its gripper close and its descent from proprioception (joint-space hand height) instead of from the carton's height, so it starts closing at about the training height and the fingers miss over the shorter carton's top.

The forward-kinematics model fits recorded eef_pos to 0.08 mm RMS in training and 0.09 mm in target. Base at (-0.5, -0.1, 0.912), tool 9.65 cm along the flange z axis, and the eef frame is the flange rotated −45° about z, so it is a reliable data model. Next I will compute, at the configurations where the policy grasps, the joint change dq that raises the grip site by 1 cm with unchanged orientation. I will compare the minimum-norm solution with the joint motion the policy itself uses when descending, and measure how much dq varies across carton positions. If dq is nearly constant (small spread relative to its mean), a constant input remap of joint_pos/cos/sin can represent "the hand is 3.6 cm higher" across all episodes.

```python
def jac6(q, eps=1e-5):
    p0,R0=fk_pos(q); N=q.shape[0]; J=np.zeros((N,6,7))
    for j in range(7):
        dq=np.zeros(7); dq[j]=eps
        p1,R1=fk_pos(q+dq)
        J[:,:3,j]=(p1-p0)/eps
        dR=np.einsum('nij,nkj->nik',R1,R0)  # R1 R0^T
        J[:,3,j]=(dR[:,2,1]-dR[:,1,2])/2/eps; J[:,4,j]=(dR[:,0,2]-dR[:,2,0])/2/eps; J[:,5,j]=(dR[:,1,0]-dR[:,0,1])/2/eps
    return J
# grasp configs in training
gq=np.array([Oo[i,tr['phase_first_step'][i,1],14:21] for i in range(100) if tr['phase_first_step'][i,1]>0])
J=jac6(gq); tgt=np.array([0,0,0.01,0,0,0])
dq_mn=np.array([np.linalg.pinv(Ji)@tgt for Ji in J])
print('min-norm dq per +1cm z: mean',dq_mn.mean(0).round(4),'std',dq_mn.std(0).round(4))
# policy's own descent motion: joint change vs eef z change during descent in last 15 steps before grasp
D=[]
for i in range(100):
    g=tr['phase_first_step'][i,1]
    if g<20: continue
    dqs=Oo[i,g,14:21]-Oo[i,g-15,14:21]; dz=Oo[i,g,51]-Oo[i,g-15,51]; dxy=Oo[i,g,49:51]-Oo[i,g-15,49:51]
    if dz<-0.01: D.append(np.r_[dqs/dz*0.01*-1*-1, dz, np.linalg.norm(dxy)])
D=np.array(D); print('n',len(D),'policy descent dq per +1cm z (sign: up): mean', (D[:,:7]).mean(0).round(4), 'std', D[:,:7].std(0).round(4), 'median |dxy| during',np.median(D[:,8]).round(4))
# validate constant mean dq: apply mean min-norm dq*3.6 at each grasp config -> resulting eef displacement & rotation
dqc=dq_mn.mean(0)*3.6
p0,R0=fk_pos(gq); p1,R1=fk_pos(gq+dqc)
rot=np.degrees(np.linalg.norm(Rr.from_matrix(np.einsum('nij,nkj->nik',R1,R0)).as_rotvec(),axis=1))
print('const dq (3.6cm): eef disp mean',(p1-p0).mean(0).round(4),'std',(p1-p0).std(0).round(4),'rot deg mean/max',rot.mean().round(2),rot.max().round(2))
print('joint_pos std (normalisation):', np.sqrt(NORM['obs_var'][14:21]).round(3))
```