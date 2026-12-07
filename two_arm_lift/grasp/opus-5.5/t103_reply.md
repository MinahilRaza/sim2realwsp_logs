HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed. The fingers therefore reach the handle bar about 3-5 steps later than in training while the arm lift stays on schedule. The anticipation should restore the time of bar contact, not the time of full closure.

With the contact-relevant width (0.042) instead of 0.03, the picture shifts. The gripper model on target trajectories gives a median +3.5 steps against the real training twins (real data: +5), and the original's modelled lag on training trajectories is +3. At this threshold best_3 is now too early: median −2, with 48% of episodes 3 or more steps early and 23% more than 5 early. C2 behaves similarly. The single 202/31 gate at 0.30-0.35 is centred (median 0 / −1, 66-68% within ±2 steps). The earlier calibration (6-7 steps lead at gap 0.03) thus targeted full closure rather than contact with the bar, which happens at bar width. Contact width varies with grasp orientation (training grasp gaps 0.022-0.041), so the most faithful test uses each episode's own value. As threshold I take the real gap when the training twin's grasp0 first holds. As reference I take that twin's real contact time. Then I compare candidate amplitudes. If F1g 0.30-0.35 is centred on per-episode contact time with a smaller early tail than best_3, I will switch to it: it is simpler, yaw-independent, and better calibrated.

```python
g0_on = np.full(100,-1); g0_gap = np.full(100,np.nan)
for s in range(100):
    gi = np.where(Ptr[s,:,2])[0]
    if len(gi): g0_on[s]=gi[0]; g0_gap[s]=(Otr_[s,gi[0],65]-Otr_[s,gi[0],66])
print('train gap at first grasp0: p10/50/90', np.nanpercentile(g0_gap,[10,50,90]).round(3), ' n', np.sum(g0_on>=0))
def lag_contact(Wd):
    gs,_ = sim_gripper(Wd, obs_tr, rg, ag); out=np.full(100,np.nan)
    for e in range(100):
        if g0_on[e]<0: continue
        op=np.where(gs[e]>0.07)[0]
        if len(op)==0: continue
        c=np.where((gs[e]<g0_gap[e]+0.002)&(np.arange(500)>op[0]))[0]
        if len(c): out[e]=c[0]-g0_on[e]
    return out
print('cand   | contact lag: <-5  -5..-3  ±2  +3..+5  >+5 | median | hover <-5 ±2 >+5 | nonhover <-5 ±2 >+5 | y<0 median, y>0 median')
LC={}
for nm,Wd in cl.items():
    lg=lag_contact(Wd); LC[nm]=lg; v=~np.isnan(lg); f=lambda m,lo_,hi_: np.mean((lg[m]>lo_)&(lg[m]<=hi_))
    print(f'{nm:7s}| '+' '.join(f'{f(v,lo_,hi_):.2f}' for lo_,hi_ in bl)+f' | {np.nanmedian(lg):+.1f} | {f(v&hov_ep,-1e9,-5.5):.2f} {f(v&hov_ep,-2.5,2.5):.2f} {f(v&hov_ep,5.5,1e9):.2f} | {f(v&~hov_ep,-1e9,-5.5):.2f} {f(v&~hov_ep,-2.5,2.5):.2f} {f(v&~hov_ep,5.5,1e9):.2f} | {np.nanmedian(lg[yrel<0]):+.1f} {np.nanmedian(lg[yrel>=0]):+.1f}')
```