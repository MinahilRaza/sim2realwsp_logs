HYPOTHESIS: The 2-step action delay turns the policy's training-time period-2 dither into a slow arm-and-gripper oscillation. In the target hold, a7 now produces runs of 3 or more consecutive "open" commands (10-24 such runs per episode vs about 0 in training), which loosen the grip and sometimes drop the cube (episodes 1, 11, 13, 17); together with the early, high grasp this explains the failures and low returns.

The gripper analysis found a direct failure mechanism. In training, a7 during hold never stays negative for more than 1-2 steps (it alternates), but in the target there are 10-24 negative runs of 3 or more steps per episode. Episodes with very long negative runs (18-32 steps: 11, 13, 17) show the cube dropping to the table (z_min 0.817) and being re-grasped, and episode 1, a failure, ends dropped. The same happened in the one comparable training case (episode 15, 23-step run). My reconstruction of the integrated finger target is uncertain (unknown gripper speed constant), so I won't rely on it. Next I'll find what drives the slow a7 oscillation in the target hold. Along hold trajectories I'll linearise the gripper output and attribute its deviations from the segment mean to input groups (Jacobian × input deviation). For each group I'll report the correlation with the actual a7 and the variance explained. A dominant contribution from the fast arm inputs (joint_acc/joint_vel) or from orientation would locate the pathway to edit.

```python
def group_contrib(W, O, groups_list):
    # linearised contribution of each group to a7 deviations from segment mean, using Jacobian at each state
    om=O.mean(0); a7=pre_out(W,O)[:,7]
    contrib={}
    for g in groups_list:
        sl=F[g]; c=np.zeros(len(O))
        for k in range(sl.start,sl.stop):
            h=max(1e-4, 0.01*s[k])
            O1=O.copy();O1[:,k]+=h;O2=O.copy();O2[:,k]-=h
            Jk=(pre_out(W,O1)[:,7]-pre_out(W,O2)[:,7])/(2*h)
            c+=Jk*(O[:,k]-om[k])
        contrib[g]=c
    return a7, contrib
gl=list(F.keys())
for nm,d,eps in [('target',tg,[0,5,7,8,10,16,19]),('train',tr,[0,3,5,9,12,17,19])]:
    stats={g:[] for g in gl}; tot=[]
    for e in eps:
        o=d['obs'][e].astype(np.float64); z=o[:,2]; tl=np.argmax(z>0.84)
        O=o[tl+30:]; a7,cb=group_contrib(Worig,O,gl); a7c=a7-a7.mean()
        for g in gl: stats[g].append((np.corrcoef(cb[g],a7c)[0,1], (cb[g]**2).mean()/(a7c**2).mean()))
        tot.append(np.corrcoef(sum(cb.values()),a7c)[0,1])
    print(nm,'linearisation fidelity corr', np.round(np.mean(tot),3))
    print(pd.DataFrame({g:np.mean(stats[g],0) for g in gl},index=['corr_with_a7','var_ratio']).T.round(3).to_string())
```