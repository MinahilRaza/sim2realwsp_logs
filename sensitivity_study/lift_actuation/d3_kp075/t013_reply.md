HYPOTHESIS: The delay makes the lateral joints oscillate slowly. This oscillation flips the gripper command into "open" for runs of 5 or more steps, long enough to run the gripper integrator back to zero, so the cube is dropped after it was lifted. The same oscillation also delays and de-centres the grasp.

This is the strongest causal link so far. Of the 18 recorded drops in the target, 15 (83%) are preceded by an a7<0 run of at least 5 steps in the last 25 steps. In train, none of the 13 drops has such a run; those 13 are a different failure, with a7 closed (median longest run 1) and fingers at 0.005–0.03, i.e. the cube squeezed out or slipping. Train hold shows a7<0 on 14.9% of steps but never long runs, because its chatter has period about 2 and the integrator filters it, whereas the target oscillation is slow (12–18 steps), so it produces long runs. Removing lateral wobble from the recorded target holds cuts a7<0 from 21.9% to 7.3% of steps and runs of 5 or more from 44 to 13. That leaves 13 residual runs, which lateral scaling does not address. To decide whether they come from in-plane motion or from where the hand sits in the state space, I will smooth all seven joints (and, separately, only the in-plane ones), count the remaining runs, and compare the hold-state distribution (eef height, finger width, dz, a7) of target and train. I will also list the gripper-row gain per input group in hold (the gripper row cannot be scaled, but its drivers can).

```python
def wobble_free_set(o,sets):
    S=o.copy(); q=o[:,F['joint_pos']].copy(); v=o[:,F['joint_vel']].copy(); a=o[:,F['joint_acc']].copy()
    sm=smooth_rows(o[:,F['joint_pos']]); smv=smooth_rows(o[:,F['joint_vel']]); sma=smooth_rows(o[:,F['joint_acc']])
    q[:,sets]=sm[:,sets]; v[:,sets]=smv[:,sets]; a[:,sets]=sma[:,sets]
    S[:,F['joint_pos']]=q; S[:,F['joint_pos_cos']]=np.cos(q); S[:,F['joint_pos_sin']]=np.sin(q); S[:,F['joint_vel']]=v; S[:,F['joint_acc']]=a
    for t in range(len(o)):
        T=fk(q[t]); p=base+T[:3,3]+toff*T[:3,2]; S[t,F['eef_pos']]=p; S[t,F['gripper_to_cube_pos']]=o[t,F['cube_pos']]-p
        for k_ in ['eef_quat','eef_quat_site']:
            qq=Rot.from_matrix(T[:3,:3]@Rel[k_]).as_quat(); S[t,F[k_]]=qq if qq@o[t,F[k_]]>0 else -qq
    return S
def a7s(X): return np.asarray(policy_forward(W,X.reshape(-1,60))[-1],float).reshape(20,500,8)[:,:,7]
def longruns(a,ls,minlen=5):
    return sum(sum(r>=minlen for r in runs((a[e]<0)&ls[e])) for e in range(20))
print('a7<0 fraction and long opening runs (>=5) on lifted steps:')
print(' raw %.3f, %d'%((a_raw[ls]<0).mean(),longruns(a_raw,ls)))
for nm,sets in [('lateral smoothed',LAT),('in-plane smoothed',INP),('all joints smoothed',LAT+INP)]:
    a_=a7s(np.array([wobble_free_set(OGa[e],sets) for e in range(20)])); print(' %s %.3f, %d'%(nm,(a_[ls]<0).mean(),longruns(a_,ls)))
# hold-state distribution: lifted steps, target vs train (train: all success seeds, lifted steps after t=100)
def feats(O,m):
    o=O[m]; return pd.DataFrame({'eefz':o[:,47],'fw':o[:,56]-o[:,57],'dz':o[:,9],'cubez':o[:,2],'|g2c_xy|':np.linalg.norm(o[:,7:9],axis=1),'wy':o[:,49]})
m_tg=ls.copy(); m_tg[:,:60]=False; m_tr=(OTa[:,:,2]>0.84); m_tr[:,:100]=False
A_=feats(OTa,m_tr).describe(percentiles=[.05,.5,.95]).loc[['5%','50%','95%']]; B_=feats(OGa,m_tg).describe(percentiles=[.05,.5,.95]).loc[['5%','50%','95%']]
print('train hold\n',A_.round(4).to_string(),'\ntarget hold\n',B_.round(4).to_string())
# a7 vs finger width: in train, when does the gripper open? a7 mean by fw bin (lifted)
for nm,O,a in [('train',OTa[idx],ATa[idx][:,:,7]),('target',OGa,AGa[:,:,7])]:
    m=(O[:,:,2]>0.84); fw_=(O[:,:,56]-O[:,:,57])[m]; aa=a[m]
    print(nm,'a7 by fw bins (lifted): ',[(round(float(lo),3),round(float(aa[(fw_>=lo)&(fw_<hi)].mean()),2)) for lo,hi in [(0.03,0.038),(0.038,0.041),(0.041,0.043),(0.043,0.046),(0.046,0.06)] if ((fw_>=lo)&(fw_<hi)).any()])
# gripper row sensitivity per input group at lifted target/hold states (train and target)
def grip_sens(O,ts):
    tot={f:[] for f in F}
    for e,t in ts:
        K,out=polJ(W,O[e,t]); 
        for f,s in F.items(): tot[f].append(np.abs(K[7,s]*std[s]).sum())
    return {f:round(float(np.mean(v)),2) for f,v in tot.items()}
ts=[(e,t) for e in range(0,20) for t in [200,300,400] if OGa[e,t,2]>0.84]
print('grip-row |dout/dx|*std summed per field at lifted target states:',grip_sens(OGa,ts[:40]))
```