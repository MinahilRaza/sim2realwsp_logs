HYPOTHESIS: the closed loop of the policy with the delayed, softer plant has an unstable (or marginal) slow oscillatory mode, with period roughly 6–14 steps, that is absent from the training loop, whose critical mode is a harmless period-2 dither.

I have the policy's local gains in each phase: mean |∂a/∂q| ≈ 11–14 per rad, |∂a/∂v| ≈ 2 per rad/s and |∂a/∂acc| ≈ 0.13 per rad/s². I'll combine them with the fitted plant (critically damped tracking of q + 0.05·A; the model reproduces the observed acc relation, 1.14 vs 1.06 and −0.72 vs −0.69) into a 7-joint linear loop with and without the delay, and compute the eigenvalues. If the training loop shows a period-2 dither and the target loop shows slow growing modes, the analysis is consistent with the recorded spectra.

```python
def build_loop(Kq,Kv,Ka,omega,delay,T=0.05,gq=1.0,gv=1.0,ga=1.0,go=1.0):
    n=7; c=np.exp(-omega*T); I=np.eye(n)
    # state: q(7), v(7), acc(7), abuf(delay*7) = [a_{t-1}, ..., a_{t-delay}]
    nb=delay*n; N=3*n+nb; Mx=np.zeros((N,N))
    iq=slice(0,n); iv=slice(n,2*n); ia=slice(2*n,3*n)
    # a_t = go*(gq*Kq q + gv*Kv v + ga*Ka acc)  (as linear map rows over state)
    Aq=np.zeros((n,N)); Aq[:,iq]=go*gq*Kq; Aq[:,iv]=go*gv*Kv; Aq[:,ia]=go*ga*Ka
    # applied action A_t
    if delay==0: AA=Aq
    else:
        AA=np.zeros((n,N)); AA[:,3*n+(delay-1)*n:3*n+delay*n]=I     # a_{t-delay}
    # plant step
    x0=-0.05*AA
    xT=c*((1+omega*T)*x0 + T*np.hstack([np.zeros((n,n)),I,np.zeros((n,N-2*n))]))
    Vm=np.hstack([np.zeros((n,n)),I,np.zeros((n,N-2*n))])
    vT=c*((1-omega*T)*Vm - omega**2*T*x0)
    Mx[iq,:]=np.hstack([I,np.zeros((n,N-n))])+0.05*AA+xT
    Mx[iv,:]=vT
    Mx[ia,:]=-omega**2*xT-2*omega*vT
    if delay>0:
        Mx[3*n:4*n,:]=Aq                       # newest a_t
        for k in range(1,delay):
            Mx[3*n+k*n:3*n+(k+1)*n,3*n+(k-1)*n:3*n+k*n]=I   # shift
    return Mx
def summarize(Mx,label):
    ev=np.linalg.eigvals(Mx); k=np.argsort(-np.abs(ev))[:4]
    s=[]
    for i in k:
        z=ev[i]; per=2*np.pi/abs(np.angle(z)) if abs(np.angle(z))>1e-6 else np.inf
        s.append((round(abs(z),3),round(per,1)))
    print(f"{label:34s} top |eig|, period(steps): {s}")
def K_from(phase_key):
    Kq=Jq[phase_key][:,:7].T; Kv=Jv[phase_key][:,:7].T; Ka=Ja[phase_key][:,:7].T      # K[i,j]= d a_i / d x_j
    return Kq,Kv,Ka
w50,w25=np.sqrt(50),np.sqrt(25)
for ph in ("hold","app"):
    Kq,Kv,Ka=K_from(ph+"_tr"); summarize(build_loop(Kq,Kv,Ka,w50,0),f"{ph}: TRAIN env (kp50, delay0)")
    Kq,Kv,Ka=K_from(ph+"_tg"); summarize(build_loop(Kq,Kv,Ka,w25,2),f"{ph}: TARGET env (kp25, delay2)")
    summarize(build_loop(Kq,Kv,Ka,w50,2),f"{ph}: kp50, delay2")
    summarize(build_loop(Kq,Kv,Ka,w25,0),f"{ph}: kp25, delay0")
```