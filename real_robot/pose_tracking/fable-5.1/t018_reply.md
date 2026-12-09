HYPOTHESIS: the policy drives a 4.6 Hz limit cycle on the real robot; I suspect the real arm's response to the reference has more dead time / lower bandwidth than the simulated PD tracking, which destabilizes the policy's velocity feedback

The unconstrained FIR fit is ill-conditioned (the reference is smooth, so taps trade off against each other and the step responses are unphysical). I replace it with a low-order parametric model fitted by grid search on a one-step prediction error: dead time d (steps) plus a first-order lag tau, q[t+1] = q[t] + (dt/tau)(ref[t-d] − q[t]), per joint and per environment, also reporting a second-order (mass-spring-damper-like) variant for the real arm. Confirmation: the real arm needs a dead time ≥ 2–3 steps beyond the sim or a much slower tau; refutation: both fit with similar (d, tau).

```python
def fit_lag_model(ref_list, q_list, dt=0.02):
    best=None
    for d in range(0, 10):
        for tau in [0.02,0.03,0.04,0.05,0.06,0.08,0.10,0.12,0.15,0.20,0.25,0.30]:
            err=0; n=0
            for ref,q in zip(ref_list,q_list):
                T=len(ref)
                pred = q[d:T-1] + (dt/tau)*(ref[0:T-1-d] - q[d:T-1])
                err += np.sum((q[d+1:T]-pred)**2); n += T-1-d
            if best is None or err/n < best[2]: best=(d,tau,err/n)
    return best
def fit_2nd(ref_list, q_list, dt=0.02):
    # q'' = wn^2 (ref_delayed - q) - 2 zeta wn q'  ; discrete via qd = diff
    best=None
    for d in range(0,8):
        for wn in [10,15,20,25,30,40,50,70]:
            for zeta in [0.3,0.5,0.7,1.0,1.4,2.0]:
                err=0; n=0
                for ref,q in zip(ref_list,q_list):
                    T=len(ref); v = np.gradient(q, dt)
                    acc = wn**2*(ref[0:T-1-d]-q[d:T-1]) - 2*zeta*wn*v[d:T-1]
                    pred = q[d:T-1] + v[d:T-1]*dt + 0.5*acc*dt*dt
                    err += np.sum((q[d+1:T]-pred)**2); n+=T-1-d
                if best is None or err/n<best[3]: best=(d,wn,zeta,err/n)
    return best
print("TARGET first-order (dead time steps, tau) / second-order (d, wn, zeta):")
for j in range(6):
    refs=[]; qs=[]
    for e in range(20):
        L=tg['length'][e]; d=logs[e]; refs.append(d[f'arm_ref_q[{j}]'][:L-1]); qs.append(d[f'arm_q[{j}]'][1:L])
    b1 = fit_lag_model(refs,qs); b2 = fit_2nd(refs,qs)
    print(f"{J[j]}: 1st d={b1[0]} tau={b1[1]} mse={b1[2]:.2e} | 2nd d={b2[0]} wn={b2[1]} zeta={b2[2]} mse={b2[3]:.2e}")
print("TRAINING:")
for j in range(6):
    refs=[]; qs=[]
    for e in range(100):
        L=tr['length'][e]; refs.append(tr['reference_q'][e,:L,j]); qs.append(tr['arm_q'][e,:L,j])
    b1 = fit_lag_model(refs,qs); b2 = fit_2nd(refs,qs)
    print(f"{J[j]}: 1st d={b1[0]} tau={b1[1]} mse={b1[2]:.2e} | 2nd d={b2[0]} wn={b2[1]} zeta={b2[2]} mse={b2[3]:.2e}")
```