HYPOTHESIS: The target plant has a 2-step action delay and about 0.7× joint response. With the policy's position/velocity feedback gains this gives lightly damped closed-loop modes at 1.5–2.5 Hz (|z| ≈ 0.945, vs train's only resonance at 8.75 Hz), so the arm rings at about 1.5 Hz. That ringing makes the gripper close too early and grasp the cube too high.

Run 49 validates the linearised loop model against the data. With the training plant, the dominant oscillatory hold mode is at 8.75 Hz, matching the observed 8.6–10 Hz chatter in training. With the target plant, the modes move to 1.45–2.5 Hz, matching the observed 1.4–1.7 Hz peak in target. The slowest mode also slows from about 47 to 67 steps, matching the 1.4× slower reach. The modes are lightly damped rather than outright unstable, so noise and the policy's own chatter excite them strongly. Now I use this model to compare fundamentally different fixes on both plants. (A) Anticipation: the network reads positions predicted τ = 0.1 s (the 2-step delay) ahead, i.e. K_v += τ·K_q, plus ±50% variants to test sensitivity. (B) Rescaling arm output strength by 0.7 (more delay-tolerant) or 1.43 (restores the steady-state speed of the weaker plant). (C) Both combined. A good fix should raise the damping of the 1.5–2.5 Hz modes (|z| well below 0.94), keep the slow mode near training speed (|z| ≈ 0.98), and not destabilise the training-plant loop. If anticipation can't damp the target modes in the model, I'll fall back to gain-based fixes.

```python
def cl_modes(K, models, tau=0.0, g=1.0):
    Kq,Kv,Ka=K
    K2=(Kq, Kv+tau*Kq, Ka)
    rho,top=closed_loop(K2,models,gain=np.full(7,g))
    # report dominant oscillatory (>0.5Hz) and slow (<0.3Hz) modes
    osc=[m for m in top if m[1]>0.5]; slow=[m for m in top if m[1]<=0.3]
    return rho, (osc[0] if osc else None), (slow[0] if slow else None)
cands=[('orig',0,1),('tau0.05',0.05,1),('tau0.10',0.10,1),('tau0.15',0.15,1),('g0.7',0,0.7),('g1.43',0,1.43),('tau0.1+g1.43',0.1,1.43),('tau0.1+g1.2',0.1,1.2)]
rows=[]
for name,tau,g in cands:
    r={'cand':name}
    for ph,K in [('pre',Kpre),('hold',Khold)]:
        for env,m in [('tr',mtr),('tg',mtg)]:
            rho,osc,slow=cl_modes(K,m,tau,g)
            r[f'{ph}_{env}_rho']=round(rho,3); r[f'{ph}_{env}_osc']=osc
    rows.append(r)
pd.DataFrame(rows).set_index('cand')
```