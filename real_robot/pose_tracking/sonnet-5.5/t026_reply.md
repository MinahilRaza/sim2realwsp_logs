HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz, which causes the sustained oscillation.

Even with logged timing the closed-loop surrogate rings far harder than the robot, including on goal 0, where the real arm settles quietly. So the surrogate is more unstable than reality, although it fits the large motions well open-loop. A likely reason is that the fit is dominated by large movements, while the real joints respond differently to small, fast commands (friction, deadband or SDK filtering). I will compare surrogate and real joint amplitude and phase on the late, small-amplitude parts only, driven open-loop by the recorded actions.

```python
def late_cmp(i, k0=150, REALp=REAL):
    n=len(tlogs[i]['q'])
    o,ov = sim_tg_openloop(i, T=n, REALp=REALp)
    q=tlogs[i]['q'][k0:n]; v=tlogs[i]['qd'][k0:n]; s=o[k0:n]; sv=ov[k0:n]
    def band(x):
        x = x - smooth(x,13); return x[8:-8]
    bv, bsv = band(v), band(sv)
    gain = np.sqrt((bsv**2).mean(0)/(bv**2).mean(0))
    # lag of sim relative to real in the ripple band
    lags=[]
    for j in range(6):
        c=[np.corrcoef(bv[6:-6,j], np.roll(bsv[:,j],-L)[6:-6])[0,1] for L in range(-4,5)]
        lags.append((int(np.argmax(c))-4, round(float(np.max(c)),2)))
    return gain, lags, np.sqrt((bv**2).mean(0)), np.sqrt((bsv**2).mean(0))
for i in [0,1,2,4,5,6,13]:
    g,l,a,b = late_cmp(i)
    print(i, tg['goal_id'][i], 'real rms', np.round(a,3), '\n      sim rms ', np.round(b,3), '\n      sim/real gain', np.round(g,2), 'lag(sim late by)', l)
```