HYPOTHESIS: the policy times its gripper from the joint-velocity profile; the target's slower, delayed arm corrupts that cue so the gripper closes too high/off-centre (toppling or corner-grasping the carton); rescaling the velocity inputs to the training scale should restore the timing, but I must check it does not delay the release over the compartment.

The release check shows a side effect: with velocity inputs ×1.39, the probability of "release" in held-over-compartment states drops (training 0.67→0.55, target 0.57→0.34), while the hold-before-compartment behaviour improves slightly. Since the policy normally releases within a few steps of arriving over the compartment while the hand is still moving, a delayed release could drop the carton beyond the compartment. I will measure, on recorded trajectories (assuming the path unchanged up to release), how many steps later the edited policy would first output a7<0 after carry onset and where the carton would be at that step (still over the compartment or not), for training and target episodes that reached carry. If the delay is a few steps and the carton remains over the compartment, the edit is safe; if the release moves outside, I need to protect the release pathway (e.g. rescale only the velocity columns' influence that matters for closing, or compensate with a bias).

```python
def release_delay(o,a,pf,W_,env):
    p7=pre7(o,W_); rows=[]
    for e in range(o.shape[0]):
        tc=pf[e,3]
        if tc<0: continue
        rec=np.where(a[e,tc:,7]<0)[0]; new=np.where(p7[e,tc:]<0)[0]
        if len(rec)==0: continue
        tr_=tc+rec[0]; tn=tc+new[0] if len(new) else 499
        rows.append((e,tc,tr_,tn,tn-tr_, comp(o[e,tr_,mp]), comp(o[e,tn,mp]), np.round(o[e,tn,mp][:2],3)))
    rows=np.array(rows,dtype=object)
    d=rows[:,4].astype(int); print(env,'n',len(rows),'release delay (new-rec) steps: median',np.median(d),' max',d.max(),' | over compartment at new release:',np.mean(rows[:,6].astype(bool)).round(2),' at recorded:',np.mean(rows[:,5].astype(bool)).round(2))
    return rows
for k in ['vel1.39','vel1.39_acc0.5','vel1.6']:
    print('==',k); r1=release_delay(tr['obs'],tr['actions'],tr['phase_first_step'],cands[k],'train'); r2=release_delay(tg['obs'],tg['actions'],tg['phase_first_step'],cands[k],'target')
print('target episodes detail (vel1.39): e, carry, rec release, new release, delay, over@rec, over@new, milk xy@new')
for r in release_delay(tg['obs'],tg['actions'],tg['phase_first_step'],cands['vel1.39'],'target'): print(r)
# how does the hand move after release in training: carton xy drift between carry onset and +15 steps
d=[np.linalg.norm(tr['obs'][e,min(tr['phase_first_step'][e,3]+15,499),mp][:2]-tr['obs'][e,tr['phase_first_step'][e,3],mp][:2]) for e in range(100) if tr['phase_first_step'][e,3]>0]
print('train: carton xy travel in 15 steps after carry onset: median', np.round(np.median(d),3))
```