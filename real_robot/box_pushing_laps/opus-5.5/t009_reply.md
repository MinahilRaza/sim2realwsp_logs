HYPOTHESIS: The target differs in the base command path in two ways: velocity is clipped at ±0.15 instead of up to 0.3, and there is extra latency of about 5 steps from smoothing plus 10 Hz sending, and another 4 (vx), 14 (vy) and 2 (wz) steps in the real walking controller. The policy's near bang-bang base commands therefore act on a slower, more delayed robot, which causes overshoot and repeated re-positioning around the box.

The stage breakdown shows that the arm-control stage adds 5 steps of smoothing and the 10 Hz SDK send adds 3 more, against 2-3 steps in total in training. The walking controller then lags 7 (vx), about 17 (vy) and 3 (wz) steps after the sent command, against 3/3/1 in training, with gain about 1 throughout. Before deciding which of these matters for the score, I need to know when laps and time accumulate. I'll write a laps function per the definition, check that it reproduces the recorded laps, and split laps and time into phases: approach (start → moving), pushing (moving → first at_goal), and settling (first at_goal → success), for target and training. If most excess laps come after first at_goal, the problem is holding and settling near the goal. If they come during pushing, the push and turn strategy is the issue.

```python
def laps_from(box_xy, box_yaw, rob_xy, end):
    d = rob_xy - box_xy
    ang = np.arctan2(d[:,1], d[:,0]) - box_yaw
    ang = np.unwrap(ang)
    k=25; sm = np.convolve(ang, np.ones(k)/k, mode='valid')
    return sm
def seg_laps(sm, a, b):
    a=max(0,min(a,len(sm)-1)); b=max(0,min(b,len(sm)-1))
    return np.sum(np.abs(np.diff(sm[a:b+1])))/(2*np.pi)
out=[]
for k,p in enumerate(P):
    bx=cols(p,'box_pos',3)[:,:2]; by=p.box_yaw.to_numpy(); rx=cols(p,'robot_pos',3)[:,:2]
    sm=laps_from(bx,by,rx,None)
    pf=G['phase_first_step'][k]; n=len(p)
    end = pf[3] if pf[3]>=0 else n-1
    mv = pf[1] if pf[1]>=0 else end; ag = pf[2] if pf[2]>=0 else end
    out.append(dict(k=k, laps_rec=G['laps'][k], laps_calc=seg_laps(sm,0,end), L_appr=seg_laps(sm,0,mv), L_push=seg_laps(sm,mv,ag), L_settle=seg_laps(sm,ag,end),
                    t_appr=mv*0.02, t_push=(ag-mv)*0.02, t_settle=(end-ag)*0.02))
tg=pd.DataFrame(out); print(tg.round(2).to_string())
outt=[]
for e in range(100):
    n=int(T['length'][e]); bp=T['box_pose'][e,:n]; rp=T['robot_pose'][e,:n]
    sm=laps_from(bp[:,:2],bp[:,2],rp[:,:2],None)
    pf=T['phase_first_step'][e]; end = pf[3] if pf[3]>=0 else n-1
    mv = pf[1] if pf[1]>=0 else end; ag = pf[2] if pf[2]>=0 else end
    outt.append(dict(e=e, succ=T['success'][e], laps_rec=T['laps'][e], laps_calc=seg_laps(sm,0,end), L_appr=seg_laps(sm,0,mv), L_push=seg_laps(sm,mv,ag), L_settle=seg_laps(sm,ag,end),
                     t_appr=mv*0.02, t_push=(ag-mv)*0.02, t_settle=(end-ag)*0.02))
tr=pd.DataFrame(outt); print(tr.head(16).round(2).to_string()); print(tr[tr.succ].median().round(2))
```