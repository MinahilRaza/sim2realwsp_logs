HYPOTHESIS: The target pot is scaled 1.2x, so its handle bars sit 2.8 cm higher and 1.4 cm farther out. The policy's saturated feedforward approach has no height feedback relative to the handle, so the outer finger lands on top of the bar (or the inner finger on the rim) about 5 cm inward. The policy then pushes down harder than outward and stays stuck. A secondary effect: it holds the pot about 2.8 cm lower than in training.

The comparison favours E4 on the stall forces. B and C leave the strong downward push in place (-20/-13 mm/step), while E4 cancels it (-6.6/+1.9) and keeps the outward push. F reaches stall forces close to E4 but raises the hold only +0.9/+1.3 cm, against +2.0/+2.2 for E4. Training-action change is similar for E4 and F (about 0.03).

Coverage is the weak point: E4's gate is on during only 56% of robot0's stuck time. Per failed episode it is very low for seed 3 (0.07), and partial for seeds 7, 8, 9 and 10 (0.40-0.59). Robot1's coverage is good (0.88).

Robot0's stuck heights reach 3.7 cm at the 95th percentile, and a tilted pot also shrinks the size cue and shifts the pot-bottom estimate. So I'll check which gate condition fails in the uncovered robot0 stuck states: height below 1 cm, height above 3.5 cm, pot bottom raised, or cue unit low. I'll look at seed 3 and the pooled states. That tells me whether to widen the height window or make the cue/pot-bottom terms robust to tilt.

```python
_,_,H0g,_,H1g,_ = policy_forward(WE4, O_.reshape(-1,119))
H0g = H0g.reshape(20,500,256); H1g = H1g.reshape(20,500,256)
r = 0; d_ = d0t
hz = -O_[..., 15]; inward = -d_[...,1]
eef_ = O_[..., 54:57]; sp = np.zeros(hz.shape); sp[:,1:] = np.linalg.norm(np.diff(eef_, axis=1), axis=-1)
e_ = 2*O_[...,2] - (O_[...,9]+O_[...,12])/2 - 0.81
stuck = (sp<0.002)&(O_[...,65]>0.03)&(e_<0.02)&~ph_[...,2]; stuck[:, :30] = False
off = stuck & ((H1g[...,71]+1)/2 < 0.5)
cu = cue(O_)
print('r0 stuck gate-off n', off.sum(), 'of', stuck.sum())
print('  among gate-off: h<1cm', np.mean(hz[off]<0.01).round(2), 'h>3.5', np.mean(hz[off]>0.035).round(2), '| lo-unit(124)<0', np.mean(H0g[...,124][off]<0).round(2), 'hi-unit(20)<0', np.mean(H0g[...,20][off]<0).round(2), 'cue-unit(7)<0.5', np.mean(H0g[...,7][off]<0.5).round(2))
print('  among gate-off: e pct', np.round(np.percentile(e_[off],[5,50,95])*100,2), 'cm; cue pct', np.round(np.percentile(cu[off],[5,50,95])*100,2), 'cm; inward pct', np.round(np.percentile(inward[off],[5,50,95])*100,1), '; height pct', np.round(np.percentile(hz[off],[5,50,95])*100,1))
e3 = idx[3] if isinstance(idx, dict) and 3 in idx else 3
m3 = stuck[e3]
print('seed3 r0 stuck: height', np.round(np.percentile(hz[e3][m3],[5,50,95])*100,1), 'inward', np.round(np.percentile(inward[e3][m3],[5,50,95])*100,1), 'e', np.round(np.percentile(e_[e3][m3],[5,50,95])*100,2), 'cue', np.round(np.percentile(cu[e3][m3],[5,50,95])*100,2))
for e_i in [3,7,9]:
    t_ = np.where(stuck[e_i])[0][::60]
    print(f' ep{e_i} t,h,in,e,gate:', [(int(t), round(float(hz[e_i,t])*100,1), round(float(inward[e_i,t])*100,1), round(float(e_[e_i,t])*100,1), round(float((H1g[e_i,t,71]+1)/2),2)) for t in t_])
```