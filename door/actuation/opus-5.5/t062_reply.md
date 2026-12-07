HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50, critically damped) plus about 2 steps of action latency. With j1 saturated, the hand presses the lever with only about half the training force while the arm still sweeps its path at about 0.75 times training speed, so the hand slides outward along the lever and the posture runs ahead of the handle. Near the latch this sliding, or the policy reading it as turn completion through its distributed phase units, ends the push before the handle reaches 1.13 rad.

The unit analysis shows the early switch is distributed, not localized.

- **Spread across many units.** At onset the raw a1 is 0.57, against 0.94 with posture restored. The top 12 second-layer units carry only 0.30 of the 0.37 difference, each 0.02–0.06.
- **They are phase units.** Each flips sign between turning and the pull phase (handle above 1.4) in training; h1[174] goes from −0.96 to +0.90 and h1[60] from +0.88 to −0.94.
- **The network is half-way into pull mode at onset.** In failing episodes these units sit midway, e.g. h1[174] at −0.06 and h1[158] already at its pull value.

A "read the handle angle instead of posture" edit would have to re-map a posture direction that also matters in reach and pull. Before choosing between a reading fix and a physical one, I need to know whether the stall is partly physical: the hand sliding outward along the lever, toward or past its end. I will fit the lever's pivot per episode from the handle-site circle in training data and compute the end effector's radial distance from the pivot (on the lever axis's plane, x–z). I compare it between training, target success and target failure through the turn and at the stall. If the failing hands sit clearly further out (near or beyond the site radius) by onset, contact loss is part of the cause and a fix must keep the hand on the lever. If the radii match, the stall is purely a decision and the phase reading is the right target.

```python
def circle_fit(P):   # P: (n,2) points in x-z plane -> center, radius (algebraic fit)
    A = np.c_[2*P, np.ones(len(P))]; b = (P**2).sum(1)
    s, *_ = np.linalg.lstsq(A, b, rcond=None); c = s[:2]; r = np.sqrt(s[2] + c@c); return c, r
piv = {}
for e in range(100):
    m = O_tr[e,:,13] > 0.05
    if m.sum() > 20:
        P = O_tr[e, m][:, [3,5]]; c, r = circle_fit(P); piv[e] = (c, r)
rs = np.array([piv[e][1] for e in piv]); print('handle-site radius about pivot (train fits): mean', rs.mean().round(4), 'sd', rs.std().round(4))
def radial(O, e, t):
    c, r = piv[e]; v = O[e, t][[49,51]] - c
    ang = np.arctan2(-v[1], -v[0]); return np.linalg.norm(v), ang
print('ep   env    rho(eef) at hq=0.3/0.6/0.9/1.0/onset-or-1.1/end  (site radius r)')
for name,O,eps in [('train',O_tr,[e for e in range(20) if S_tr[e]]),('tg succ',O_tg,succ),('tg fail',O_tg,fails)]:
    R=[]
    for e in eps:
        if e not in piv: continue
        row=[]
        for h in [0.3,0.6,0.9,1.0]:
            t=first(O[e,:,13]>h); row.append(radial(O,e,t)[0] if t>=0 else np.nan)
        t = ons[e] if (name=='tg fail') else first(O[e,:,13]>1.1); row.append(radial(O,e,t)[0])
        row.append(radial(O,e,499)[0]); row.append(piv[e][1]); R.append(row)
    R=np.array(R); print(f'{name:8s} mean', np.round(np.nanmean(R,0),3))
e=4; print('tg ep4 rho over stall t=230..330 step 20:', [round(radial(O_tg,e,t)[0],3) for t in range(230,331,20)], ' r', round(piv[e][1],3))
# lever angle vs angle of eef about pivot (both measured from the -x axis, downward positive)
for name,O,e in [('train',O_tr,4),('tg fail',O_tg,4),('tg succ',O_tg,3)]:
    t=first(O[e,:,13]>1.0); rho,ang = radial(O,e,t); c,r = piv[e]; vs = O[e,t][[3,5]]-c; angs=np.arctan2(-vs[1],-vs[0])
    print(f'{name} ep{e} hq=1.0: eef angle about pivot {ang:.2f} rad, site angle {angs:.2f}, rho {rho:.3f}')
```