HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity-feedback read-outs (joint velocities, fingertip velocity and the rattling gripper velocity) having too much high-frequency gain for the robot's slower, laggier command path. (2) About 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. The saved edit C (velocity read-outs ×0.5, gripper velocity ×0, error read-out ×1.35) addresses both.

Two results matter here.
- Goal 0, where the arm sits near full extension, is also unstable on the robot (max |λ| 1.77; recorded tip speed up to 0.41 m/s). Edit C stabilises it (0.88), so the run leaves goal 0 calmly for the next goal even though goal 0 itself remains out of reach.
- C changes far-phase joint targets considerably more than A: mean max-joint change 0.23 rad versus 0.10 rad for A, p90 0.58 rad. Its commanded fingertip direction changes by only ~8° (run 51).

That pattern suggests the error boost mostly changes redundant (orientation) joints, which do not move the fingertip. But large posture changes during the approach could matter for self-contact or for the arm's final posture, so I want to see which joints change. I will break down the far-phase target changes per joint for A, C and a milder C′ (err ×1.2). For each I will also report the change in commanded fingertip position (cm) and the distance of the commanded joints from their soft limits. If the changes sit mainly in el1/wr1 (rolls), with fingertip changes of a few cm and no approach to joint limits, the far-phase difference is benign.

```python
def far_joint_breakdown(Wd, D, es):
    dth=[]; dtip=[]; marg=[]
    lo=np.array([-2.618,-3.142,0,-2.793,-1.833,-2.880]); hi=np.array([3.142,0.524,3.142,2.793,1.833,2.880])
    for e in es:
        L=int(D['length'][e]); o=D['obs'][e,:L]; d,v=dist_speed(D,e); sel=np.where(d>0.3)[0][::3]
        if len(sel)==0: continue
        a0=np.clip(policy_forward(W_orig,o[sel])[-1][:,:6],-1,1); a1=np.clip(policy_forward(Wd,o[sel])[-1][:,:6],-1,1)
        th0=center+a0*half; th1=center+a1*half
        dth.append(np.abs(th1-th0)); dtip.append(np.linalg.norm(commanded_tip(Wd,o[sel])-commanded_tip(W_orig,o[sel]),axis=1))
        marg.append(np.minimum(th1-lo,hi-th1).min(1))
    dth=np.concatenate(dth); dtip=np.concatenate(dtip); marg=np.concatenate(marg)
    return dth.mean(0), np.percentile(dth,90,axis=0), dtip.mean(), np.percentile(dtip,90), (marg<0.05).mean()
for name,Wd in [('A',make_edit(0.5,0)), ('C1.2',None), ('C1.35',Wc)]:
    if Wd is None:
        Wd={k:v.copy() for k,v in make_edit(0.5,0).items()}; Wd['W0'][:,ERR_COLS]*=1.2
    m,p90,tm,tp,lim=far_joint_breakdown(Wd,tr,range(100))
    print(f'{name}: far |dtheta| mean per joint {np.round(m,3)} p90 {np.round(p90,3)} | cmd-tip change mean {tm*100:.1f} cm p90 {tp*100:.1f} | frac cmds within 0.05 rad of a limit {lim:.3f}')
m,p90,tm,tp,lim=far_joint_breakdown(W_orig,tr,range(100)); print('orig: frac cmds within 0.05 rad of limit %.3f'%lim)
```