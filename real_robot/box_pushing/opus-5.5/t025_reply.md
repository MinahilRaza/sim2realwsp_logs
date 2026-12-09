HYPOTHESIS: The target's base velocity path differs from training in two ways. A per-component ±0.15 cap distorts the commanded direction and curvature in most steps, and it adds about 0.15-0.3 s of extra lag. Everything else in the command path (arm-control stage gain ≈0.97, arm tracking, observation pipeline) matches training.

The arm-control stage passes the velocity command through with the same gain in both environments (0.95-0.97 in training, 0.97-0.98 in the target), so the cap and the slower response are the only base-path differences. To quantify the lag properly and to have a data model for offline checks, I will fit a simple per-axis response model, measured = gain · first-order-lag_τ(command delayed by d steps), to the commanded and measured velocities. I will fit it in both environments with scipy (a model of the data, not of the policy). The fitted (d, τ) pairs will tell me how much extra lag the target has in each axis, in time and in "training-equivalent" time after a uniform half-speed rescaling. I expect the target to show a larger d or τ, especially for vy. If the target lag after rescaling is close to training, latency compensation is secondary; if it stays much larger, I should also consider an anticipation edit.

```python
from scipy.optimize import minimize
def sim_resp(u, d, tau, g, dt=0.02):
    a = np.exp(-dt/max(tau,1e-3)); y=np.zeros_like(u); s=0.0
    ud = np.r_[np.zeros(d), u[:len(u)-d]] if d>0 else u
    for i in range(len(u)):
        s = a*s + (1-a)*ud[i]; y[i]=g*s
    return y
def fit_axis(pairs):
    best=None
    for d in range(0,25):
        def loss(p):
            tau,g=p; err=0; n=0
            for u,y in pairs:
                yy=sim_resp(u,d,tau,g); err+=np.sum((yy-y)**2); n+=len(y)
            return err/n
        r=minimize(loss,[0.1,1.0],method='Nelder-Mead',options={'xatol':1e-3,'fatol':1e-7,'maxiter':200})
        if best is None or r.fun<best[0]: best=(r.fun,d,r.x)
    return best
res={}
for i,nm in enumerate(['vx','vy','wz']):
    pairs_t=[]
    for c in C[:6]:
        u=c[f'cmd_vel[{i}]'].values[:1500]; y=(c[f'lin_vel_b[{i}]'] if i<2 else c['ang_vel_b[2]']).values[:1500]; pairs_t.append((u,y))
    pairs_r=[]
    for k in range(6):
        n=min(int(tr['length'][k]),1500); u=tr['vel_command'][k,:n,i]; y=(tr['base_lin_vel_b'][k,:n,i] if i<2 else tr['base_ang_vel_b'][k,:n,2]); pairs_r.append((u,y))
    bt=fit_axis(pairs_t); br=fit_axis(pairs_r)
    res[nm]=(bt,br)
    print(nm,'TARGET d=%d steps tau=%.3fs gain=%.2f mse=%.4f'%(bt[1],bt[2][0],bt[2][1],bt[0]),' | TRAIN d=%d tau=%.3fs gain=%.2f mse=%.4f'%(br[1],br[2][0],br[2][1],br[0]))
```