HYPOTHESIS: The 2-step action latency destabilizes the policy's stiff fast loops, mainly the wrist and elbow posture loops (the dominant fast mode sits ~40% on joint 4, ~18% on joint 3, ~13% on joint 6). The half-stiffness servo halves the static stiffness and torque of every output, which plausibly causes the load-dependent posture drift and the stall. A good fix restores torque where the load is carried (large joints) without raising the delay-critical wrist loops.

Participation analysis shows the fast mode in the target model is concentrated in joint 4 (36–40%), joint 3 (15–19%) and joint 6 (13–21%). Joints 4 and 6 have very stiff self-feedback (∂a/∂q ≈ −20 and −49 per rad, ∂a/∂v ≈ −8 and −5). The single-joint models show doubling gain destabilizes joint 4 (|λ| 1.04) and nearly joint 6 (0.99), while joints 0–3 become better damped at c=2 (j2 0.82, j3 0.85). That suggests joint-selective gain compensation: restore the servo's halved stiffness (×2) on the shoulder/elbow joints that carry the contact load, and leave the wrist at ×1. I'll evaluate per-joint output-gain vectors in the coupled closed-loop model, with and without velocity-input detuning, for turn and reach states. I'm looking for a configuration with fast-mode modulus at or below the current target (≈0.90 median, ≈0.98 p90) and, ideally, near training (0.79).

```python
def closed_loop_eigs3(Kq,Kv,Ka,kp,kd,delay,cvec,av=1.0,aa=1.0,avvec=None):
    dq_u,dq_v,dv_u,vv=servo_mats(kp,kd); n=7; nx=3*n+delay*n; out=[]
    C=np.diag(cvec); AV=np.diag(avvec) if avvec is not None else av*np.eye(n)
    for i in range(len(Kq)):
        Kq_i=Kq[i,:7]; Kv_i=Kv[i,:7]@AV; Ka_i=Ka[i,:7]*aa
        Pa=np.zeros((n,nx)); Pa[:,0:n]=Kq_i; Pa[:,n:2*n]=Kv_i+Ka_i*KAPPA; Pa[:,2*n:3*n]=-Ka_i*KAPPA; Pa=C@Pa
        A=np.zeros((nx,nx)); I=np.eye(n)
        if delay==0: U=Pa
        else: U=np.zeros((n,nx)); U[:,3*n+(delay-1)*n:3*n+delay*n]=I
        A[0:n,0:n]=I; A[0:n,n:2*n]+=dq_v*I; A[0:n]+=dq_u*U; A[n:2*n,n:2*n]=vv*I; A[n:2*n]+=dv_u*U; A[2*n:3*n,n:2*n]=I
        if delay>0:
            A[3*n:4*n]=Pa
            for k in range(1,delay): A[3*n+k*n:3*n+(k+1)*n,3*n+(k-1)*n:3*n+k*n]=I
        out.append(np.linalg.eigvals(A))
    return out
cands={'c1':[1]*7,'c2 all':[2]*7,'c2 j0-3':[2,2,2,2,1,1,1],'c2 j0-2':[2,2,2,1,1,1,1],'c2 j0-3,5':[2,2,2,2,1,2,1],'c1.5 j0-3':[1.5]*4+[1]*3,
       'c2 j0-3, wrist .7':[2,2,2,2,.7,.7,.7],'c2 j0-2, j3-6 .8':[2,2,2,.8,.8,.8,.8]}
rows=[]
for name,cv in cands.items():
    for av in [1.0,0.5]:
        s=summarize2(closed_loop_eigs3(Kq,Kv,Ka,25,10,2,cv,av,av)); s2=summarize2(closed_loop_eigs3(Kq_r,Kv_r,Ka_r,25,10,2,cv,av,av))
        rows.append(dict(cfg=name,av=av,turn_med=s['fast_med'],turn_p90=s['fast_p90'],per=s['period_med'],reach_med=s2['fast_med'],reach_p90=s2['fast_p90'],slow_unst=s['frac_slow_unst']))
print(pd.DataFrame(rows).to_string())
```