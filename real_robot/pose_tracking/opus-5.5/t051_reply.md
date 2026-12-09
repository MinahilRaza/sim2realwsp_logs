HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity read-outs having too much high-frequency loop gain for the robot's command path; edit A addresses this. (2) A smaller, environment-independent part of the hold offset arises because about 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. Raising the arm's error read-out ×1.35 (candidate C) makes the arm deliver the full intended correction.

Candidate C behaves as intended on every check so far:
- Predicted hold equilibria shrink in 99% of training successes: median 3.22 → 2.74 cm, p90 4.70 → 3.96, max 5.09 → 4.40. The share above 4.5 cm falls from 18% to 0%.
- On the robot, goal 2 moves 4.40 → 3.65 and goal 3 5.37 → 4.44 cm. Goal 0 stays out of reach (6.75).
- Loop margins are unchanged: robot nominal 0.44/0.60, worst of nine plant variants 0.84, training 0.43.
- Approach: the command moves on average +1.15 cm further toward the goal, with clipping unchanged.

What remains unchecked is the far phase (d > 0.3 m). There err5 reaches 5–6, and ×1.35 pushes it slightly beyond the PPO input range. So I will compare the commanded fingertip displacement (FK(θ_des) − current tip) of C and the original at far states: the angle between them and the ratio of their lengths, in training and robot rollouts, plus the first step after each goal switch. Small angles and ratios near 1 mean the long-range reach is preserved.

```python
def far_check(Wd, D, es, label):
    ang=[]; rat=[]; first=[]
    for e in es:
        L=int(D['length'][e]); o=D['obs'][e,:L]; d,v=dist_speed(D,e)
        sel=np.where(d>0.3)[0]
        idx=np.r_[sel[::4], 0]
        oo=o[idx]; tip=oo[:,F['hist5_target_b']]-oo[:,F['hist5_err5']]/5
        p0=commanded_tip(W_orig,oo); p1=commanded_tip(Wd,oo)
        d0=p0-tip; d1=p1-tip
        cs=np.sum(d0*d1,1)/(np.linalg.norm(d0,axis=1)*np.linalg.norm(d1,axis=1)+1e-9)
        ang+=list(np.degrees(np.arccos(np.clip(cs[:-1],-1,1)))); rat+=list(np.linalg.norm(d1[:-1],axis=1)/(np.linalg.norm(d0[:-1],axis=1)+1e-9))
        first.append((np.degrees(np.arccos(np.clip(cs[-1],-1,1))), np.linalg.norm(d1[-1])/(np.linalg.norm(d0[-1])+1e-9)))
    ang=np.array(ang); rat=np.array(rat); first=np.array(first)
    print(f'{label}: far states n={len(ang)} angle between commanded displacements median {np.median(ang):.1f} deg p90 {np.percentile(ang,90):.1f}; length ratio median {np.median(rat):.3f} p10 {np.percentile(rat,10):.3f} p90 {np.percentile(rat,90):.3f} | first step: angle median {np.median(first[:,0]):.1f} ratio median {np.median(first[:,1]):.3f}')
far_check(WC,tr,range(100),'C TRAIN'); far_check(WC,tg,range(20),'C TARGET')
far_check(Wc,tr,range(100),'A TRAIN')
```