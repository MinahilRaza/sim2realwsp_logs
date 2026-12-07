HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10). The arm wobbles and descends about 8 steps too early relative to its lateral convergence (xy error 26 mm versus 12 mm when 14 mm above the cube), so it pushes the cube, grasps badly and later drops it.

M1 (lead + velocity cut + gains 0.40/0.85) is below 1 in every phase and in both environments. This includes grasp 0.961, lift 0.937 and the large-amplitude wobble states (0.794 and 0.958), and delay 3 is at most 1.008. It also cuts the fraction of hand-open commands on recorded target hold states from 18.5% to 10.8%, and on training ones from 18.4% to 6.5%. Lead/cut alone fails (1.18 in the grasp). Gain-only (.3,.6) is a credible alternative, but it does not reduce the open commands. The remaining risk of lowering gains is slow convergence before the cube is reached, so I compare the slow modes: their time constants and Cartesian content (y position, yaw), for training versus target with M1 and with gain-only. If M1's lateral and yaw modes are much slower than the ~70-step approach, I will raise the gain.

```python
def slow(Wt,o,h,R,d,k=5):
    K=[x.mean(0)[:7] for x in gains(Wt,o,h)]; n=7; I=np.eye(n); N=21+7*d; M=np.zeros((N,N)); Kq,Kv,Kc=K
    A=np.block([[I,R['Hv']*I,0*I],[0*I,R['Dv']*I,0*I],[0*I,R['Cv']*I,0*I]]); B=np.vstack([R['Ha']*I,R['G']*I,R['Ca']*I])
    if d==0: M=A+B@np.hstack([Kq,Kv,Kc])
    else:
        M[:21,:21]=A; M[:21,21+(d-1)*n:21+d*n]=B; M[21:28,:21]=np.hstack([Kq,Kv,Kc])
        for i in range(1,d): M[21+i*n:21+(i+1)*n,21+(i-1)*n:21+i*n]=np.eye(n)
    w,V=np.linalg.eig(M); Jp=Jz(o).mean(0)
    # angular jacobian in hand frame (yaw = rotation about hand z)
    q=o[:,10:17].astype(float); R0=geom(q)[3]; Jr=np.zeros((3,7))
    for j in range(7):
        dd=np.zeros((1,7)); dd[0,j]=1e-4; Jr[:,j]=((geom(q+dd)[3]*R0.inv()).as_rotvec()/1e-4).mean(0)
    for i in [i for i in np.argsort(-np.abs(w)) if w[i].imag>-1e-12][:k]:
        v=V[:7,i]; v=v/np.linalg.norm(v); print('    |l|=%.3f tau=%.0f steps'%(abs(w[i]),-1/np.log(min(abs(w[i]),.9999))),'T=%.0f'%(2*np.pi/max(abs(np.angle(w[i])),1e-3)),'xyz(m/rad)',np.abs(Jp@v),'rot xyz',np.abs(Jr@v),'q',np.real(v))
for nm in ('reach','pregrasp'):
    o,h=PH[nm]
    print(nm,'train orig d0'); slow(weights,o,h,RT,0)
    print(nm,'target M1 d2'); slow(M1,o,h,RG,2)
    print(nm,'target gain-only(.3,.6) d2'); slow(CAND['gain-only (.3,.6)'],o,h,RG,2)
rep(CAND['gain-only (.3,.6)'],'gain-only (.3,.6)')
```