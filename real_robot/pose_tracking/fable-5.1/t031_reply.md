HYPOTHESIS: the policy's velocity-feedback loop has a small stability margin; the sim plant (2-step delay + reference generator + PD-tracked joints with second-order dynamics, Kp 150–200, Kd 6–12) kept it stable, while on the robot the SDK follower's lag turns it into a 4.6 Hz limit cycle; my sim control must use a second-order joint model fitted to the training data

The actuator config confirms PD joints (stiffness 150–200, damping 6–12, delayed PD up to 3 physics steps), i.e. second-order joint dynamics with a natural frequency plausibly in the 5–10 Hz range — a very different velocity response from my first-order tracker. I now fit per-joint (wn, ζ) and a possible small delay by multi-step simulation at 2 ms substeps on the training reference_q → arm_q, arm_qd, scoring position and velocity R²; then I rebuild the sim control with this model and check agreement with the recorded training outcomes. Confirmation: a good velocity R² (>0.95) with the second-order model and ≥ 20/25 agreement of the sim surrogate with the recorded successes.

```python
def sim_2nd(ref_steps, q0, qd0, wn, zeta, delay_sub=0, dt=0.02, sub=10):
    # ref_steps: per-20ms reference values (end of step); interpolate linearly within step; delay in substeps
    T=len(ref_steps); h=dt/sub; q=q0; v=qd0; out_q=[]; out_v=[]
    refs_fine = []
    prev = ref_steps[0]
    for t in range(T):
        for s in range(1, sub+1):
            refs_fine.append(prev + (ref_steps[t]-prev)*s/sub)
        prev = ref_steps[t]
    refs_fine = np.array(refs_fine)
    k=0
    for t in range(T):
        for s in range(sub):
            r = refs_fine[max(k-delay_sub,0)]; k+=1
            acc = wn*wn*(r-q) - 2*zeta*wn*v
            v = v + acc*h; q = q + v*h
        out_q.append(q); out_v.append(v)
    return np.array(out_q), np.array(out_v)
best2 = {}
for j in range(6):
    best=None
    for wn in [15,20,25,30,35,40,50,60,80]:
        for zeta in [0.4,0.6,0.8,1.0,1.3,1.7]:
            for dsub in [0,5,10]:
                num_q=0; den_q=0; num_v=0; den_v=0
                for e in [1,5,13,21,37,53]:
                    L=tr['length'][e]; rq=tr['reference_q'][e,:L,j]; aq=tr['arm_q'][e,:L,j]; av=tr['arm_qd'][e,:L,j]
                    sq, sv = sim_2nd(rq, aq[0], av[0], wn, zeta, dsub)
                    num_q += np.sum((sq-aq)**2); den_q += np.sum((aq-aq.mean())**2); num_v += np.sum((sv-av)**2); den_v += np.sum((av-av.mean())**2)
                r2q = 1-num_q/den_q; r2v = 1-num_v/den_v
                sc = r2q + r2v
                if best is None or sc > best[0]: best=(sc, wn, zeta, dsub, r2q, r2v)
    best2[j]=best
    print(f"{J[j]}: wn={best[1]} zeta={best[2]} delay_sub={best[3]} R2 pos {best[4]:.4f} vel {best[5]:.4f}")
```