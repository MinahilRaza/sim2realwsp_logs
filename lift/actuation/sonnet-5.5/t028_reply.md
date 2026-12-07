HYPOTHESIS: the target oscillation is a delay-induced instability of the policy's joint-space feedback loop, involving mainly the wrist and redundant joints (0, 2, 4, 5, 6), while joints 1 and 3 carry the saturated descent and lift. A targeted gain reduction on the involved joints' output rows could therefore stabilise it without slowing the descent.

Output gain 0.6–0.7 brings the oscillatory eigenvalue to ≤0.95 for all kp from 20 to 40 (training reference: 0.994 approach, 0.932 hold). But scaling all seven arm rows uniformly also slows joints 1 and 3, which are saturated during descent. I'll look at which joints participate in the unstable mode (eigenvector participation) and test per-joint row gains in the loop model.

```python
def build_loop_v(Kq,Kv,Ka,omega,delay,gvec,gq=1.0,gv=1.0,ga=1.0):
    # per-joint output gains: scale rows of K
    G=np.diag(gvec)
    return build_loop(G@Kq,G@Kv,G@Ka,omega,delay,gq=gq,gv=gv,ga=ga)
def mode_participation(Kq,Kv,Ka,kp,gvec=np.ones(7),delay=2):
    Mx=build_loop_v(Kq,Kv,Ka,np.sqrt(kp),delay,gvec)
    ev,V=np.linalg.eig(Mx); cx=np.where(np.abs(ev.imag)>1e-3)[0]; i=cx[np.argmax(np.abs(ev[cx]))]
    vq=np.abs(V[7:14,i]); return abs(ev[i]), vq/vq.sum()       # velocity components (joints 0..6)
for ph,(Kq,Kv,Ka) in (("approach",(Kq_a,Kv_a,Ka_a)),("hold",(Kq_h,Kv_h,Ka_h))):
    lam,p=mode_participation(Kq,Kv,Ka,25); print(ph,"unstable/oscillatory mode |eig| %.3f"%lam,"joint participation (vel):",p.round(2))
def osc_v(Kq,Kv,Ka,kp,gvec,delay=2):
    ev=np.linalg.eigvals(build_loop_v(Kq,Kv,Ka,np.sqrt(kp),delay,np.array(gvec,float))); cx=ev[np.abs(ev.imag)>1e-3]
    return round(float(np.abs(cx).max()),3) if len(cx) else 0.0
cands={"all 1.0":[1]*7,"all 0.6":[0.6]*7,"wrist/redundant 0.6, j1,j3 1.0":[0.6,1,0.6,1,0.6,0.6,0.6],"wrist/redundant 0.6, j1,j3 0.8":[0.6,0.8,0.6,0.8,0.6,0.6,0.6],
       "wrist/red 0.5, j1,j3 0.8":[0.5,0.8,0.5,0.8,0.5,0.5,0.5],"all but j1,j3 0.4, j1,j3 1":[0.4,1,0.4,1,0.4,0.4,0.4],"only j4,j6 0.5":[1,1,1,1,0.5,1,0.5]}
print("\nper-joint-gain variants: osc |eig| for kp=25/35/40, approach | hold")
for nm,g in cands.items():
    print(f"{nm:34s}", [ (osc_v(Kq_a,Kv_a,Ka_a,kp,g), osc_v(Kq_h,Kv_h,Ka_h,kp,g)) for kp in (25,35,40)])
```