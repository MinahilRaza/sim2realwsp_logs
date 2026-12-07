HYPOTHESIS: The 2-step action delay plus the halved arm stiffness change the arm's dynamic state (velocities, accelerations, orientation) during the descent, and the policy reads this as "ready to close": its gripper output at a given height is shifted toward closing (at 3.5-4 cm above the cube, a7 is about 0.3 higher than in training), so it closes about 1 cm too high, grips the top of the cube, and the cube is held low or slips.

The binned curves show the decision shift directly: at gripper-to-cube z = -3.5 cm the mean a7 is -0.42 in training (10% positive) but -0.11 in the target (39% positive), and at -3.0 cm it is -0.32 vs -0.01. The fingers start moving substantially earlier in the target. The earlier matched-pair analysis gave a much smaller gap, but it pooled heights from -4.5 to -0.5 cm and used only one nearest match per state, so I'll redo it more carefully. I'll use the same 20 episodes in both environments, restrict to the critical band (-4.5 to -2.5 cm, fingers still open, gripper centred over the cube), match each target state to the training state of the same episode at the closest height, and quantify per input group how much of the a7 gap a swap removes.

```python
def band_pairs(e, lo=-4.5, hi=-2.5):
    otr=tr['obs'][e].astype(np.float64); otg=tg['obs'][e].astype(np.float64)
    def idx(o):
        op=o[:,56]-o[:,57]; gz=o[:,9]*100; xy=np.linalg.norm(o[:,7:9],axis=1)
        tl=np.argmax(o[:,2]>0.84) if (o[:,2]>0.84).any() else 300
        return np.array([t for t in range(5,min(tl,300)) if op[t]>0.077 and lo<gz[t]<hi and xy[t]<0.04])
    it=idx(otr); ig=idx(otg)
    if len(it)==0 or len(ig)==0: return None
    return otr[[it[np.argmin(np.abs(otr[it,9]-otg[t,9]))] for t in ig]], otg[ig]
As=[];Bs=[]
for e in range(20):
    r=band_pairs(e)
    if r is None: continue
    Bs.append(r[0]); As.append(r[1])
A=np.concatenate(As); B=np.concatenate(Bs)
aA=policy_forward(Worig,A)[5][:,7]; aB=policy_forward(Worig,B)[5][:,7]
print('n',len(A),'a7 target states',aA.mean().round(3),'a7 matched train states',aB.mean().round(3), 'height diff (cm)', ((A[:,9]-B[:,9])*100).mean().round(3))
rows={}
for g in groups:
    A2=A.copy(); A2[:,F[g]]=B[:,F[g]]; B2=B.copy(); B2[:,F[g]]=A[:,F[g]]
    rows[g]=[(policy_forward(Worig,A2)[5][:,7]-aA).mean(), (policy_forward(Worig,B2)[5][:,7]-aB).mean(), np.abs((A[:,F[g]]-B[:,F[g]])/s[F[g]]).mean()]
print(pd.DataFrame(rows,index=['tg<-tr','tr<-tg','mean|dx| (norm)']).T.round(3).to_string())
# field-level mean differences of normalized inputs for dynamic fields
for g in ['joint_vel','joint_acc','gripper_qvel','eef_quat']:
    print(g,'target-train mean (norm units)', ((A[:,F[g]]-B[:,F[g]])/s[F[g]]).mean(0).round(2))
```