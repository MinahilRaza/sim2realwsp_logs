HYPOTHESIS: The target plant's 2-step action delay plus slower joint response puts the policy's high-gain position loop (about 3-step time constant) past its delay tolerance, producing the lightly damped 1.5–2.5 Hz ringing. The fix must lower effective loop gain or add phase lead without adding high-frequency gain.

Run 50 was informative but the table was cut off. Naive anticipation (K_v += τ·K_q) clearly makes things worse: τ = 0.1 pushes the training-plant loop to ρ = 1.56 (unstable at 10 Hz) and the target hold loop to 1.085. Doubling the velocity feedback under delay is destabilising, so simple kinematic prediction through the joint_vel inputs is ruled out. Reducing arm output strength (g = 0.7) removed the oscillatory modes from the top six, at the cost of a slower slow mode. Raising it (g = 1.43, to restore speed) destabilises. I'll print the full table plus a few diagnostic variants to see which feedback path drives the ringing: velocity gain alone halved, acceleration gain removed, and gain 0.5/0.6/0.8. That separates "too much position gain" from "too much velocity/accel feedback". If ringing damping tracks only the overall gain, a physically justified output-strength reduction is the right lever; if it is driven by the velocity path, editing the joint_vel inputs is better.

```python
def cl_modes2(K, models, sq=1.0, sv=1.0, sa=1.0, g=1.0, tau=0.0):
    Kq,Kv,Ka=K
    K2=(sq*Kq, sv*Kv+tau*Kq, sa*Ka)
    Kq_,Kv_,Ka_=[k[:7] for k in K2]
    rho,top=closed_loop(K2,models,gain=np.full(7,g))
    osc=[m for m in top if m[1]>0.5]; slow=[m for m in top if m[1]<=0.3]
    return f"{rho:.3f} osc{osc[0] if osc else '-'} slow{slow[0][0] if slow else '-'}"
cands=[('orig',{}),('g0.5',dict(g=0.5)),('g0.6',dict(g=0.6)),('g0.7',dict(g=0.7)),('g0.8',dict(g=0.8)),
       ('Kv*0.5',dict(sv=0.5)),('Kv*0',dict(sv=0.0)),('Ka*0',dict(sa=0.0)),('Kq*0.7',dict(sq=0.7)),('Kq*0.5',dict(sq=0.5))]
for name,kw in cands:
    out=[name.ljust(8)]
    for ph,K in [('pre',Kpre),('hold',Khold)]:
        for env,m in [('tr',mtr),('tg',mtg)]:
            out.append(f"{ph}-{env}: "+cl_modes2(K,m,**kw))
    print(" | ".join(out))
```