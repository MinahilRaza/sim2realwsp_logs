HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's dip-and-close grasp depth is set by absolute arm height, so its first closure lands on or above the short carton's top, and recovery through slow retries often fails.

The kinematic model tracks the descent well (about 2 mm drift over 40 steps), but it lacks finger-carton contact. Without contact the modelled fingers close fully, and the policy then re-opens and descends further, which is its retry behaviour. That makes the model's commit and grasp depths unreliable in absolute terms, so I won't base the decision on them. A more direct test of the fix is the decision variables at geometry-matched states. I'll take recorded training approach states (15 steps before to 5 after commit) and map each into the target world: the hand lowered by Δ through exact per-state IK and the carton lowered 1.84 cm. If the edited network on these target-world states gives the same grip and vertical commands as the original network on the training states, with the unedited network clearly differing, then the edited policy will make training decisions at training-equivalent finger-to-top geometry.

```python
def to_target_world(O, Delta, s):
    """map real training states to target-world states: hand down by Delta (exact IK), carton centre down by s."""
    O2=O.copy()
    for n in range(len(O)):
        q=O[n,14:21]; qn=q+dq_up(q,-Delta)
        O2[n,14:21]=qn; O2[n,21:28]=np.cos(qn); O2[n,28:35]=np.sin(qn)
        T=fk_flange(qn); p=fk_eef(qn); O2[n,49:52]=p
        Rn=Rot.from_matrix(T[:3,:3])*Rfl2eef; qq=Rn.as_quat()
        if np.dot(qq,O[n,52:56])<0: qq=-qq
        O2[n,52:56]=qq; qs=(Rn*Rsite).as_quat()
        if np.dot(qs,O[n,56:60])<0: qs=-qs
        O2[n,56:60]=qs
        O2[n,9]-=s; mp=O2[n,7:10]
        O2[n,0:3]=Rn.inv().apply(mp-p)
        rq=(Rn.inv()*Rot.from_quat(O[n,10:14])).as_quat()
        if np.dot(rq,O[n,3:7])<0: rq=-rq
        O2[n,3:7]=rq
    return O2
# commit-aligned windows in training
rows=[]
for e in range(100):
    a=tr['actions'][e]; k=commit_idx(a[:,7])
    if k<20: continue
    for t in range(k-15,k+6): rows.append((e,t,t-k))
rows=np.array(rows); Otr=tr['obs'][rows[:,0],rows[:,1]]
Otw=to_target_world(Otr, 0.037, 0.0184)
a_tr=policy_act(W_orig,Otr); a_orig_tw=policy_act(W_orig,Otw); a_edit_tw=policy_act(WE,Otw)
vz_tr=cmd_disp(Otr,a_tr)[:,2]; vz_o=cmd_disp(Otw,a_orig_tw)[:,2]; vz_e=cmd_disp(Otw,a_edit_tw)[:,2]
print('rel  | grip: train  orig@tw  edit@tw | vz_cmd mm: train orig edit | |da| orig edit')
for r in range(-15,6,2):
    m=rows[:,2]==r
    print(f'{r:+3d} | {a_tr[m,7].mean():+.2f} {a_orig_tw[m,7].mean():+.2f} {a_edit_tw[m,7].mean():+.2f} | {1000*vz_tr[m].mean():+6.1f} {1000*vz_o[m].mean():+6.1f} {1000*vz_e[m].mean():+6.1f} | {np.abs(a_orig_tw[m]-a_tr[m]).mean():.3f} {np.abs(a_edit_tw[m]-a_tr[m]).mean():.3f}')
```