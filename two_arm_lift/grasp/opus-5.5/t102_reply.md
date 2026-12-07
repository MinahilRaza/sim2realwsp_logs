HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed. In the real data its fingers reach contact width about 5 steps later than in the training twin, while robot0's arm lift (−1 step) and robot1's closure (0) stay on schedule. The robot0 grasp is therefore not yet formed when the lift starts.

The absolute timings settle the closed-loop question. In the real target episodes the arms do not wait. Robot0's closure to gap < 0.042 is delayed by a median of +5 steps, its arm lift start by −1, robot1's closure by 0, and pot rise by +3, the last because robot0 is not yet holding when the lift begins. So the original account stands, and the recorded pot rise was a poor reference. The real delay at the contact-relevant width (0.042; training grasp gaps are 0.022-0.041) is 5 steps. My amplitude calibration used 6-7 steps at gap 0.03, so the anticipation may be about 1-2 steps too strong. That would explain part of the early tail. I will re-evaluate the lag distributions at threshold 0.042, against the real training closure time at the same threshold as reference. First I check that the gripper model reproduces the real +5 delay for the original policy. If the edits come out with a negative median lag at 0.042, a smaller amplitude is physically justified. That would lower early-high risk at almost no cost in lateness.

```python
tcr_tr = np.array([real_close(Otr_[s]) for s in range(100)])   # real train closure at 0.042
def lag042(Wd, thr=0.042):
    gs,_ = sim_gripper(Wd, obs_tr, rg, ag); out=np.full(100,np.nan)
    for e in range(100):
        op=np.where(gs[e]>0.07)[0]
        if len(op)==0 or tcr_tr[e]<0: continue
        c=np.where((gs[e]<thr)&(np.arange(500)>op[0]))[0]
        if len(c): out[e]=c[0]-tcr_tr[e]
    return out
# validation: model on TARGET traj for orig vs twin real
gso,_ = sim_gripper(W_orig, Ot, rg, ag)
val = [mod_close(gso,e) - real_close(Otr_[int(seeds_t[e])]) for e in range(20)]
print('validation orig: model(target traj) - twin real @0.042:', val, ' median', np.median([v for v in val if abs(v)<60]))
cl = {'orig':W_orig,'best3':Wc3,'F1g.25':two_term(0.25,17,0),'F1g.30':two_term(0.3,17,0),'F1g.35':two_term(0.35,17,0),'F1g.40':two_term(0.4,17,0),'C2':C['C2 A.2+V.35']}
print('cand   | lag@0.042: <-5  -5..-3  ±2  +3..+5  >+5 | median | hover <-5, ±2, >+5 | nonhover <-5, ±2, >+5')
bl = [(-1e9,-5.5),(-5.5,-2.5),(-2.5,2.5),(2.5,5.5),(5.5,1e9)]
for nm,Wd in cl.items():
    lg=lag042(Wd); v=~np.isnan(lg); f=lambda m,lo_,hi_: np.mean((lg[m]>lo_)&(lg[m]<=hi_))
    print(f'{nm:7s}| '+' '.join(f'{f(v,lo_,hi_):.2f}' for lo_,hi_ in bl)+f' | {np.nanmedian(lg):+.1f} | {f(v&hov_ep,-1e9,-5.5):.2f} {f(v&hov_ep,-2.5,2.5):.2f} {f(v&hov_ep,5.5,1e9):.2f} | {f(v&~hov_ep,-1e9,-5.5):.2f} {f(v&~hov_ep,-2.5,2.5):.2f} {f(v&~hov_ep,5.5,1e9):.2f}')
```