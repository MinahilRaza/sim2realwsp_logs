HYPOTHESIS: the closed-loop oscillation in the target comes from excess feedback gain in the delayed loop (growth rate 1.026 in approach, 0.986 in hold, periods 7.8–13.7 steps), and the right repair is to reduce the policy's effective arm-feedback gain, not to add velocity-based anticipation.

Option (B), anticipation by velocity extrapolation, made the loop worse (|λ| up to 1.5), because the in-flight commands are unobserved and the extra velocity lead adds high-frequency gain. Option (A), reducing gain, removes the oscillatory mode: a global arm output gain of 0.8 gives real eigenvalues only, with |λ| 0.997 in approach (the integrator pole) and 0.958 in hold. I'll now check how robust this is to the uncertainty in the arm stiffness (kp 20–40) and compare output-gain scaling against removing the acc pathway, looking only at the oscillatory (complex) eigenvalues.

```python
def osc_eig(Kq,Kv,Ka,kp,delay=2,**kw):
    ev=np.linalg.eigvals(build_loop(Kq,Kv,Ka,np.sqrt(kp),delay,**kw))
    cx=ev[np.abs(ev.imag)>1e-3]; 
    if len(cx)==0: return 0.0,np.inf
    i=np.argmax(np.abs(cx)); z=cx[i]; return round(float(abs(z)),3), round(float(2*np.pi/abs(np.angle(z))),1)
print("max oscillatory |eig| (period) : approach | hold ;  rows=kp, cols=variant")
variants={"orig":{}, "go0.9":dict(go=0.9),"go0.8":dict(go=0.8),"go0.7":dict(go=0.7),"go0.6":dict(go=0.6),"go0.5":dict(go=0.5),
          "ga0":dict(ga=0.0),"ga0+go0.8":dict(ga=0.0,go=0.8),"ga0.5+go0.8":dict(ga=0.5,go=0.8)}
print("variant       "+"  ".join(f"kp={kp:<3d}          " for kp in (20,25,30,35,40)))
for nm,kw in variants.items():
    cells=[]
    for kp in (20,25,30,35,40):
        a=osc_eig(Kq_a,Kv_a,Ka_a,kp,**kw); h=osc_eig(Kq_h,Kv_h,Ka_h,kp,**kw)
        cells.append(f"{a[0]:.3f}|{h[0]:.3f}")
    print(f"{nm:13s} "+"   ".join(f"{c:15s}" for c in cells))
print("\nTRAIN reference (kp50, delay0) osc eig: approach",osc_eig(*K_from("app_tr"),50,delay=0),"hold",osc_eig(*K_from("hold_tr"),50,delay=0))
```