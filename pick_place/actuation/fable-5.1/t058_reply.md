HYPOTHESIS: the policy times its gripper from the joint-velocity profile; the target arm's 2-step delay and ~0.72× speed make the slow descent read as "arrival", so the gripper closes too high/off-centre (toppling or corner-grasping the carton); reading velocities on the training scale (W0 velocity columns ×1/0.72) should restore the timing.

The phase-wise analysis shows the velocity rescale acts where intended: the gripper output changes mainly during transit and final approach (sign flips 8–20% of steps) and almost not during hold/lift (1%) or carry (2%), with joint actions changing by ≈0.1 on average; zeroing the acceleration channel instead disturbs the post-release behaviour badly (40% gripper sign flips in training), so I will not remove it. Now the decisive offline check for the timing: for the four target episodes that toppled the carton after an early commit (2, 10, 15, 16) and for all training episodes, I compute the first committed close of the edited policy on the recorded states and the height d_z at that moment. Confirmation: the edited policy should no longer commit at d_z 0.09–0.12 m in those target episodes (commit pushed later/lower), while in training episodes the commit should remain near the recorded step and height (so the training behaviour is largely preserved).

```python
def commit_from_pre(p7):
    pos=p7>0.9
    for t in range(len(pos)-3):
        if pos[t:t+3].all(): return t
    return -1
def commit_table(o,a,pf,W_,eps):
    p7=np.clip(pre7(o,W_),-1,1); rows=[]
    for e in eps:
        c0=first_commit(a[e]); c1=commit_from_pre(p7[e])
        dz0=o[e,c0,ep_pos][2]-o[e,c0,mp][2] if c0>=0 else np.nan; dz1=o[e,c1,ep_pos][2]-o[e,c1,mp][2] if c1>=0 else np.nan
        rows.append((e,c0,round(float(dz0),3),c1,round(float(dz1),3)))
    return rows
for k in ['vel1.39','vel1.6','vel1.39_acc0.5']:
    print('==',k,' target: (ep, rec commit, dz, new commit, dz)'); print(commit_table(tg['obs'],tg['actions'],tg['phase_first_step'],cands2.get(k,cands.get(k)),range(20)))
W_=cands2['vel1.39']
rows=commit_table(tr['obs'],tr['actions'],tr['phase_first_step'],W_,range(100))
d=np.array([(r[3]-r[1]) for r in rows if r[1]>=0 and r[3]>=0]); dz1=np.array([r[4] for r in rows if r[3]>=0]); dz0=np.array([r[2] for r in rows if r[1]>=0])
print('TRAIN vel1.39: commit shift (new-rec) steps: median',np.median(d),'10-90%',np.percentile(d,[10,90]),' n no-commit new:',sum(r[3]<0 for r in rows))
print('  dz at rec commit median',np.round(np.median(dz0),3),' at new commit median',np.round(np.median(dz1),3), ' frac new commit with dz>0.09:', np.round(np.mean(dz1>0.09),2), ' rec:', np.round(np.mean(dz0>0.09),2))
# target time series for the toppling episodes
for e in [2,16]:
    p_o=pre7(tg['obs'][e,30:75],W); p_n=pre7(tg['obs'][e,30:75],W_)
    dz=tg['obs'][e,30:75,ep_pos][:,2]-tg['obs'][e,30:75,mp][:,2]
    print('ep',e,'steps 30-74: dz / pre7 orig / pre7 vel1.39'); print(' dz  ',np.round(dz[::3],3)); print(' orig',np.round(p_o[::3],1)); print(' new ',np.round(p_n[::3],1))
```