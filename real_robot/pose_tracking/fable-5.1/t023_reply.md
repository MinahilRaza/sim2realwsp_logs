HYPOTHESIS: the real actuation is an SDK trajectory follower re-planning 0.2 s cubics toward the 0.2-s-ahead predicted reference at 10 Hz with ~0.04 s latency; this amplifies and delays the policy's near-goal corrections, producing the 4.6 Hz limit cycle — but my follower model is still too aggressive, so its open-loop fidelity must be checked against the recorded sent commands before using it to evaluate edits

The cubic-follower surrogate is unstable like the real robot, but its limit cycle is ~3x larger and dominated by slow wander, so something bounds the real cycle that the model lacks. Before trusting it for edit evaluation, I validate the plant model open-loop: drive the follower model with the recorded `sent_arm` commands (new command when `sent_arm_t` changes, activated after the latency) and compare the simulated joint trajectory with the measured one, per joint, in R² and in oscillation amplitude (std during steps 150+), for several latencies; and I check the real joints' peak speeds for signs of velocity saturation. Confirmation of a faithful plant model: R² ≥ 0.98 with amplitude ratio ≈ 1 on the oscillating segments; a systematic amplitude mismatch would show which plant feature (extra lag, speed limit) is missing.

```python
def follower_openloop(sent_seq, cmd_steps, q0, qd0, n, latency=2, duration=0.2, dt=0.02, speed_cap=None, track_tau=0.0):
    q = q0.copy(); qd = qd0.copy(); plan=None; pending=[]; out_q=[]; out_qd=[]
    cmd_iter = 0
    for t in range(n):
        while cmd_iter < len(cmd_steps) and cmd_steps[cmd_iter] == t:
            pending.append((t+latency, sent_seq[cmd_iter])); cmd_iter += 1
        while pending and pending[0][0] <= t:
            _, tgt = pending.pop(0); plan = (t, q.copy(), qd.copy(), tgt, duration)
        if plan is not None:
            t0, qs, vs, tgt, D = plan; te=(t-t0+1)*dt
            if te >= D: qn=tgt.copy(); vn=np.zeros(6)
            else:
                a2=(3*(tgt-qs)-2*vs*D)/D**2; a3=(-2*(tgt-qs)+vs*D)/D**3
                qn = qs+vs*te+a2*te**2+a3*te**3; vn = vs+2*a2*te+3*a3*te**2
            if speed_cap is not None:
                step = qn - q; lim = speed_cap*dt; step = np.clip(step, -lim, lim); qn = q+step; vn = step/dt
            if track_tau>0:
                qn = q + (dt/track_tau)*(qn-q); vn=(qn-q)/dt
        else: qn=q.copy(); vn=np.zeros(6)
        q=qn; qd=vn; out_q.append(q.copy()); out_qd.append(qd.copy())
    return np.array(out_q), np.array(out_qd)

def openloop_eval(e, latency, duration=0.2, speed_cap=None, track_tau=0.0, verbose=False):
    d=logs[e]; L=tg['length'][e]
    st = d['sent_arm_t'][:L]; sent = np.stack([d[f'sent_arm[{j}]'][:L] for j in range(6)],1)
    new = np.where(np.diff(st) != 0)[0] + 1   # row index where a new command appears (sent during step idx-1? recorded after step)
    # command issued during step k is recorded in row k (t is after commands handled). It affects q read at rows >= k+1.
    cmd_steps = new; sent_seq = sent[new]
    q_meas = np.stack([d[f'arm_q[{j}]'][:L] for j in range(6)],1); qd_meas = np.stack([d[f'arm_qd[{j}]'][:L] for j in range(6)],1)
    qs, _ = follower_openloop(sent_seq, cmd_steps, q_meas[0].copy(), qd_meas[0].copy(), L, latency, duration, speed_cap=speed_cap, track_tau=track_tau)
    # q simulated at end of step t corresponds to measurement at row t+1
    r2 = 1 - np.sum((qs[:-1]-q_meas[1:])**2, 0)/np.sum((q_meas[1:]-q_meas[1:].mean(0))**2, 0)
    seg = slice(150, L-1)
    ratio = qs[seg].std(0)/q_meas[seg].std(0) if L>200 else np.full(6,np.nan)
    return r2, ratio
for e in [1,2,5]:
    for lat in [0,1,2,3]:
        r2, ratio = openloop_eval(e, lat)
        print(f"r{e} lat={lat}: R2 {np.round(r2,3)}  osc-amp ratio sim/real {np.round(ratio,2)}")
print("with extra tracking lag 0.05 s, lat=1:")
for e in [1,2,5]:
    r2, ratio = openloop_eval(e, 1, track_tau=0.05); print(f"r{e}: R2 {np.round(r2,3)} ratio {np.round(ratio,2)}")
# real peak joint speeds during oscillation
for e in [1,2,5]:
    d=logs[e]; L=tg['length'][e]
    print(f"r{e} max|qd| per joint (steps 150+):", np.round([np.abs(d[f'arm_qd[{j}]'][150:L]).max() for j in range(6)],2), " sent-cmd step sizes max:", np.round(np.abs(np.diff(np.stack([d[f'sent_arm[{j}]'][150:L] for j in range(6)],1),axis=0)).max(0),3))
```