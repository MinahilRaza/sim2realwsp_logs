HYPOTHESIS: a smooth first-order lag alone does not destabilize the policy (the surrogate settles with either set of taus and reproduces the steady-state distances), so the real destabilizer must be the real actuation's dead time/prediction structure — the SDK executes the reference predicted 0.2 s ahead with ~0.05–0.1 s latency and 10 Hz command updates, which amplifies the policy's near-goal corrections (sent-command std 2x the reference) and adds phase lag

The surrogate is useful: it reproduces the real steady-state offsets (0.034/0.042/0.048 m for goals 1–3, 0.07 m for goal 0 = the training behaviour) but with a pure first-order lag it never oscillates, so lag alone is refuted as the cause. I now identify the plant by multi-step open-loop simulation (much more discriminative than one-step prediction) on the oscillating rollouts: candidate models are first-order lag + dead time driven by the wrapper reference, or driven by the actually sent command (held between 10 Hz updates), scored by the R² of the simulated vs measured joint trajectory. Confirmation: a model with substantial dead time (≥ 3–5 steps) or driven by the amplified sent command fits far better than the pure lag; I will then plug that plant into the surrogate and check whether it reproduces the 4.6 Hz oscillation.

```python
def sim_plant(u, q0, tau, d, dt=0.02):
    # u: input trajectory (ref or sent command) indexed per step; q[t+1] = q[t] + dt/tau (u[t-d] - q[t])
    T=len(u); q=np.zeros(T); q[0]=q0
    for t in range(T-1):
        uu = u[max(t-d,0)]
        q[t+1] = q[t] + (dt/tau)*(uu-q[t])
    return q
def score(u_list, q_list, tau, d):
    num=0; den=0
    for u,q in zip(u_list,q_list):
        qs = sim_plant(u, q[0], tau, d); num += np.sum((qs-q)**2); den += np.sum((q-q.mean())**2)
    return 1-num/den
osc_rollouts = [1,2,5,6,9,10,13,14,17,18]
taus=[0.03,0.05,0.07,0.10,0.13,0.16,0.20,0.25,0.30]; ds=range(0,9)
for j in [2,3,4,5]:
    refs=[]; sents=[]; qs=[]
    for e in osc_rollouts:
        L=tg['length'][e]; d=logs[e]
        # measured q at start of step t+1 responds to inputs of step t -> align: q[1:], inputs[:-1]
        qs.append(d[f'arm_q[{j}]'][1:L]); refs.append(d[f'arm_ref_q[{j}]'][:L-1]); sents.append(d[f'sent_arm[{j}]'][:L-1])
    best_ref = max(((score(refs,qs,tau,dd),tau,dd) for tau in taus for dd in ds))
    best_sent = max(((score(sents,qs,tau,dd),tau,dd) for tau in taus for dd in ds))
    # also detrended (oscillation-only) score: high-pass the signals
    print(f"{J[j]}: REF-driven best R2={best_ref[0]:.4f} tau={best_ref[1]} d={best_ref[2]} | SENT-driven best R2={best_sent[0]:.4f} tau={best_sent[1]} d={best_sent[2]}")
# Same for training to see what model the sim arm has (using reference_q -> arm_q)
for j in [2,3,4,5]:
    refs=[]; qs=[]
    for e in range(0,100,5):
        L=tr['length'][e]; refs.append(tr['reference_q'][e,:L-1,j]); qs.append(tr['arm_q'][e,1:L,j])
    best_ref = max(((score(refs,qs,tau,dd),tau,dd) for tau in [0.02,0.03,0.04,0.05,0.07,0.10] for dd in range(0,4)))
    print(f"TRAIN {J[j]}: REF-driven best R2={best_ref[0]:.4f} tau={best_ref[1]} d={best_ref[2]}")
```