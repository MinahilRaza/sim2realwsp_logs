HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). In the reach model this makes robot0's peak joint speed 0.59 rad/s instead of 0.33. Its grip-site path drifts 31 mm from the trained path by step 10 and 79 mm by step 24, and it ends farther from its handle (0.101 m vs 0.058 m). Through the shared network, robot1's path also shifts by 27 mm.

The batch model reproduces the single-episode version exactly. It shows the target damping change alone is enough to produce the overshoot and the faster reach seen in the recordings. Recorded robot0 reaches occur at steps 9–15 in the target against about 20 in training. Now I'll compare a few physically motivated strengths of the two learned-pathway fixes, using the same metrics. Fix B scales robot0's velocity input columns by m (bias-corrected so zero velocity still reads as zero) and robot0's action rows by s. Fix C scales only the action rows. The physically derived values are m = 1.44 and s = 0.85; I'll also show neighbouring values to see how sensitive the outcome is, not to pick a winner automatically. A fix that addresses the cause should bring robot0's deviation, peak speed and step-24 distance close to the reference, without increasing robot1's deviation.

```python
mu=NORM['obs_mean'].astype(np.float64); sd=np.sqrt(NORM['obs_var'].astype(np.float64)+NORM['epsilon'])
print('clip_obs', NORM['clip_obs'])
def make_B(m, s, cols=range(40,47), rows=range(0,7)):
    W={n:np.asarray(W0[n]).copy() for n in NAMES}
    cols=list(cols); rows=list(rows)
    if m!=1.0:
        W['b0']=W['b0']+W['W0'][:,cols]@((m-1)*mu[cols]/sd[cols])
        W['W0'][:,cols]*=m
    W['W2'][rows,:]*=s; W['b2'][rows]*=s
    return W
cands={'C s=0.85':make_B(1.0,0.85),'C s=0.7':make_B(1.0,0.7),'C s=0.55':make_B(1.0,0.55),
       'B m=1.2 s=0.85':make_B(1.2,0.85),'B m=1.44 s=0.85':make_B(1.44,0.85),'B m=1.8 s=0.85':make_B(1.8,0.85),'B m=1.44 s=1':make_B(1.44,1.0)}
SIM={}
for k,W in cands.items():
    SIM[k]=sim_batch(W,O0_all,(0.525,1.05),25)
    metrics(SIM[k][0],k+' [tgt]')
```