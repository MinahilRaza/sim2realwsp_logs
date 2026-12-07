HYPOTHESIS: The target gripper's fingers respond more slowly to the open/close command (slower actuation, lower gain or extra lag). The arm dynamics look essentially unchanged.

The linear arm model fitted on training data transfers to the target with near-zero bias (≤0.0002 rad/step) and the same action and velocity coefficients. Target RMSE is up to ~2x higher, which may reflect different contact situations rather than different arm dynamics; I'll check that later. The finger-model print crashed on a float formatting call, so I'll redo it. I'll also look directly at closing events: the first step where the command switches from open to close after the fingers are fully open. I'll average the finger-position trajectory over the following ~15 steps in each environment. A slower, lagged closing curve in the target with the same end position would confirm a slower gripper actuator, and would tell me by how much and how many steps of lag.

```python
for nm,(o,a) in {'train':(tr['obs'],tr['actions']), 'target':(obs_t,act_t)}.items():
    X,y=g_xy(o,a); m=LinearRegression().fit(X,y)
    print(nm, 'finger vel model coef [sign(a), a, vel, pos]', m.coef_.round(4), round(float(m.intercept_),4), 'R2', round(m.score(X,y),3))
def close_events(obs, act, H=20):
    out=[]
    for e in range(obs.shape[0]):
        a=act[e,:,7]
        for t in range(5,500-H):
            if a[t]>0 and np.all(a[t-3:t]<0) and obs[e,t,60]>0.033:
                out.append((e,t,obs[e,t:t+H,60]-obs[e,t:t+H,61], a[t:t+H])); break
    return out
for nm,(o,a) in {'train':(tr['obs'],tr['actions']), 'target':(obs_t,act_t)}.items():
    ev=close_events(o,a)
    W=np.array([x[2] for x in ev]); A=np.array([x[3] for x in ev])
    print(nm, 'n events', len(ev), 'mean finger gap after close command (m):')
    print('  gap', W.mean(0).round(4))
    print('  frac a7>0', (A>0).mean(0).round(2))
```