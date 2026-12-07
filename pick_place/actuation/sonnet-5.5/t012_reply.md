HYPOTHESIS: in the target the policy's trajectories are slower and its velocity and acceleration inputs are weaker, so state-dependent triggers (gripper close, release) fire at the wrong geometry. Ep 13 drops the carton at x=0.17-0.20, outside the compartment, because it releases earlier than the matched training episode.

For a more direct test I will match each target step to the training step of the same episode with the nearest task state (grip-site and carton positions plus finger width), ignoring velocities. For matched states I can then measure the true target/train ratio of the velocity, acceleration and gripper-velocity channels. I can also score candidate edits by how closely the edited policy's action on the target observation agrees with the original policy's intended action on the matched training observation.

```python
import numpy as np
def match_pairs(i, T=350, thr=1.0):
    Ot=O_tg[i,:T]; Or=O_trall[i]
    def feat(O): 
        w=(O[...,60]-O[...,61])
        return np.concatenate([O[...,49:52]/0.02, O[...,7:10]/0.02, w[...,None]/0.01],-1)
    Ft=feat(Ot); Fr=feat(Or)
    D=((Ft[:,None,:]-Fr[None,:,:])**2).sum(-1)
    j=D.argmin(1); c=np.sqrt(D.min(1))
    return j,c
pairs=[]
for i in range(20):
    j,c=match_pairs(i)
    ok=(c<2.5)
    pairs.append((i,j,c,ok))
    print(i,'matched frac',ok.mean().round(2),'median match cost',np.median(c).round(2))
# Build matched arrays
Tt=[];Tr=[]
for i,j,c,ok in pairs:
    idx=np.where(ok)[0]
    Tt.append(O_tg[i,idx]); Tr.append(O_trall[i,j[idx]])
Tt=np.concatenate(Tt); Tr=np.concatenate(Tr)
print('matched pairs',len(Tt))
# Moving-only: use pairs where train speed notable
for nm,sli in [('joint_vel',sl['joint_vel']),('joint_acc',sl['joint_acc']),('gripper_qvel',sl['gripper_qvel'])]:
    x=Tr[:,sli]; y=Tt[:,sli]
    slope=[(x[:,k]@y[:,k])/(x[:,k]@x[:,k]) for k in range(x.shape[1])]
    corr=[np.corrcoef(x[:,k],y[:,k])[0,1] for k in range(x.shape[1])]
    print(nm,'slope target~train per dim',np.round(slope,2),' corr',np.round(corr,2))
# Intended actions vs actual
Aint=policy_act(W,Tr); Aorig=policy_act(W,Tt)
print('orig policy: mean|a_target_obs - a_intended| arm',np.abs(Aorig[:,:7]-Aint[:,:7]).mean().round(3),' a7',np.abs(Aorig[:,7]-Aint[:,7]).mean().round(3),' a7 sign disagree',((Aorig[:,7]>0)!=(Aint[:,7]>0)).mean().round(3))
for vf,af in [(1.0,1.0),(1.4,1.0),(1.4,2.0),(1.0,2.0),(1.7,2.5),(2.0,3.0)]:
    Ws=scaled_W(vf,af); Ae=policy_act(Ws,Tt)
    print(f'vel x{vf} acc x{af}: arm |d|={np.abs(Ae[:,:7]-Aint[:,:7]).mean():.3f}  a7 |d|={np.abs(Ae[:,7]-Aint[:,7]).mean():.3f} a7 sign disagree={((Ae[:,7]>0)!=(Aint[:,7]>0)).mean():.3f}')
```