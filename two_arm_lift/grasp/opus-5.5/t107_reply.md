HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed. The fingers therefore reach the handle bar about 4-6 steps later than in training while the arm lift stays on schedule. The 0.30 single-gate anticipation restores most of that lead.

The speed-robustness sweep supports the new edit. F1g.30 keeps the median contact lag within −1..0 steps for target ramp rates 0.111-0.13, and +3/−2 at 0.09/0.15. best_3 is already too early (−2 to −5) for rates of 0.111 and above. The per-seed table, however, shows a systematic discrepancy. On the real target trajectories, the real finger gap reaches each twin's contact width about 2 steps later than the gripper model predicts for the original policy (real median about +6 versus model +4). If the model underestimates the real delay, the 0.30 amplitude leaves about 2 steps of residual lateness and a slightly larger amplitude would be justified. If the excess real lag comes from contact (fingers stopping on an off-centre bar) or from a different a7 sequence, the model is right. To separate these, I will replay the recorded real a7 commands through the ramp model and compare the time from close onset to gaps of 0.042/0.035/0.03 with the real fingers, in both environments, keeping only episodes where the fingers close in free air before reaching the bar. A real-minus-replay bias near 0 means the 0.30 calibration stands; a consistent +2 means it should be revised upward.

```python
def replay_times(O, A, r, a, thrs=(0.042,0.035,0.03)):
    out=[]
    for e in range(O.shape[0]):
        o=O[e]; a7=A[e,:,7]; g=o[:,65]-o[:,66]
        op=np.where(g>0.07)[0]
        if len(op)==0: continue
        # first sustained close command after gripper open
        t0=-1
        for t in range(op[0], 470):
            if np.all(a7[t:t+3]>0) and g[t]>0.06: t0=t; break
        if t0<0: continue
        c=-1.0; s=o[t0,65]; sim=[]
        # replay from t0 with c initialised from current opening (assume fully open c=-1)
        for t in range(t0, min(t0+40,499)):
            c=np.clip(c+r*np.sign(a7[t]),-1,1); s=s+a*(0.02*(1-c)-s); sim.append(2*s)
        sim=np.array(sim); real=g[t0+1:t0+1+len(sim)]
        row=[]
        for th in thrs:
            tr_=np.where(real<th)[0]; ts_=np.where(sim<th)[0]
            row.append((tr_[0] if len(tr_) else np.nan) - (ts_[0] if len(ts_) else np.nan))
        out.append(row)
    return np.array(out)
for nm,O,A,r_,a_ in [('target', Ot, dtg['actions'], rg, ag), ('train', Otr_, dtr['actions'], rt, at_)]:
    d_ = replay_times(O, A, r_, a_)
    print(f'{nm}: n={len(d_)} real-minus-replay steps to reach gap 0.042/0.035/0.030: median', np.nanmedian(d_,0), ' mean', np.nanmean(np.clip(d_,-10,10),0).round(2), ' p25/p75', np.nanpercentile(d_,[25,75],axis=0).round(1).tolist())
```