HYPOTHESIS: the policy's high-gain joint-space feedback (about 11–14 action units per rad, plus velocity and acceleration terms) was tuned for an immediate, stiffer plant. With the 2-step command delay the closed loop becomes unstable (approach) or marginal (hold), with oscillation periods of 13.7 and 7.8–17.6 steps. Both match the observed spectral peaks (7.5 and 14.3 steps) in the target and are absent in training.

Linear loop eigenvalues: TRAIN is stable in hold (|λ| 0.94) and marginal in approach (0.997, a pure integrator mode). TARGET has |λ| 1.026 in approach (period 13.7) and 0.986 in hold (period 7.8), and delay alone at kp 50 would give 1.15–1.17. So the softer arm partly offsets the delay, but not enough. I'll compare two fundamentally different fixes in the loop model: (A) lower the feedback gain (global arm output gain, or removing acc/vel terms) and (B) anticipation, i.e. feeding the network the state extrapolated by the delay (q̂ = q + τ·v, v̂ = v + τ·acc), which adds phase lead without lowering the gain.

```python
def eig_report(Kq,Kv,Ka,omega=w25,delay=2,**kw):
    ev=np.linalg.eigvals(build_loop(Kq,Kv,Ka,omega,delay,**kw)); i=np.argmax(np.abs(ev)); z=ev[i]
    per=2*np.pi/abs(np.angle(z)) if abs(np.angle(z))>1e-6 else np.inf
    return round(abs(z),3), round(per,1)
Kq_a,Kv_a,Ka_a=K_from("app_tg"); Kq_h,Kv_h,Ka_h=K_from("hold_tg")
print("== (A) gain reduction (target env: kp25, delay 2) -> (max|eig|, period); columns: approach | hold")
for go in (1.0,0.8,0.65,0.5,0.35):
    print(f" global arm output gain {go:4.2f}:", eig_report(Kq_a,Kv_a,Ka_a,go=go), eig_report(Kq_h,Kv_h,Ka_h,go=go))
for ga in (0.0,0.5):
    print(f" acc-input gain {ga}:", eig_report(Kq_a,Kv_a,Ka_a,ga=ga), eig_report(Kq_h,Kv_h,Ka_h,ga=ga))
for gv in (0.0,0.5,1.5):
    print(f" vel-input gain {gv}:", eig_report(Kq_a,Kv_a,Ka_a,gv=gv), eig_report(Kq_h,Kv_h,Ka_h,gv=gv))
for gq in (0.5,0.75):
    print(f" pos-input gain {gq}:", eig_report(Kq_a,Kv_a,Ka_a,gq=gq), eig_report(Kq_h,Kv_h,Ka_h,gq=gq))
print("== (B) anticipation: q_hat=q+tq*v ; v_hat=v+tv*acc  => Kv'=Kv+tq*Kq ; Ka'=Ka+tv*Kv")
for tq in (0.0,0.05,0.1,0.15,0.2):
    row=[]
    for tv in (0.0,0.05,0.1):
        ra=eig_report(Kq_a,Kv_a+tq*Kq_a,Ka_a+tv*(Kv_a+tq*Kq_a)); rh=eig_report(Kq_h,Kv_h+tq*Kq_h,Ka_h+tv*(Kv_h+tq*Kq_h))
        row.append((tv,ra,rh))
    print(f" tq={tq:4.2f}", row)
```