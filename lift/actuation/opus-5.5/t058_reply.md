HYPOTHESIS: The target's 2-step action delay (plus about 0.7× joint response) makes the policy's lateral (y) position correction ring at about 2–2.5 Hz during the approach. Because the gripper output is strongly sensitive to eef y-velocity (−8.9 per m/s), that ringing drives a7 over threshold while the gripper is still about 1.8 cm above the cube centre, and the swings also misplace the fingers.

Run 57 shows the mechanism directly. Aligned at close onset, the target's a7 oscillates with a period of about 8–10 steps (−0.61 → −0.09 → −0.46 → +0.14), in phase with the lateral eef speed (2.3 ↔ 3.7 cm/s). The onset rides an oscillation peak at rel −1.83 cm. In training a7 rises smoothly as the descent decelerates (vz −4.6 → −3.6 cm/s) and fires at rel −0.81 cm. Mapping the gripper output's joint-velocity sensitivity into eef space gives −8.86 per m/s in y vs +2.66 in z, so lateral ringing dominates the gripper's dynamic cue. The cause to fix is the arm loop's lack of tolerance to the delay. Next I compare two fundamentally different cause-level fixes in the validated loop model. (1) Uniform arm-output strength reduction, g = 0.75. (2) An "anticipate pending actions" fix: since each action lands 2 steps late, the policy treats the two still-pending actions as equal to its current one and acts on the predicted position. Given the policy's own position gain K_q and the data-fitted pending displacement P (from the target ARX), this reduces to rescaling the arm outputs by (I − P·K_q)⁻¹. That gives per-direction gain reductions derived from physics rather than a tuned scalar. I'll report modes, slow-mode speed and low-frequency gripper fluctuation for both plants. The better fix should bring target fluctuation near training's 1.8 without making the training-plant loop unstable.

```python
# pending-action displacement per joint from the TARGET ARX model: actions a[t-2]=a[t-1]=1 (pending), else 0; q displacement by t+2
def pending_disp(m):
    al,be,_=m; na=len(al); nb=len(be)
    T=20; v=np.zeros(T); a=np.zeros(T); t0=10; a[t0-2]=1; a[t0-1]=1
    for t in range(6,T-1):
        v[t+1]=sum(al[i]*v[t-i] for i in range(na))+sum(be[L]*a[t-L] for L in range(nb))
    dq=sum(cdq[0]*v[t+1]+cdq[1]*v[t] for t in range(t0,t0+2))
    return dq
P=np.array([pending_disp(mtg[j]) for j in range(7)])
print("pending displacement per unit action (rad):",np.round(P,4))
Kq_avg=0.5*(Kpre[0][:7]+Khold[0][:7])
Msm=np.linalg.inv(np.eye(7)-np.diag(P)@Kq_avg)
print("Smith-like output map diag:",np.round(np.diag(Msm),3)," offdiag max",np.round(np.abs(Msm-np.diag(np.diag(Msm))).max(),3))
ev=np.linalg.eigvals(Msm); print("eig of map:",np.round(np.sort(np.abs(ev)),3))
def modes_with_map(K,models,Mmap):
    Kq,Kv,Ka=K
    K2=tuple(np.vstack([Mmap@k[:7],k[7:]]) for k in (Kq,Kv,Ka))
    rho,top=closed_loop(K2,models)
    osc=[m for m in top if m[1]>0.5]; slow=[m for m in top if m[1]<=0.3]
    lf=a7_fluct(K2,models,1.0)
    return f"rho {rho:.3f} osc {osc[0] if osc else '-'} slow {slow[0][0] if slow else '-'} a7lf {lf[0] if lf else 'unstable'}"
for name,Mm in [('orig',np.eye(7)),('g0.75',0.75*np.eye(7)),('smith',Msm)]:
    for ph,K in [('pre',Kpre),('hold',Khold)]:
        print(f"{name:6s} {ph:4s} | train: {modes_with_map(K,mtr,Mm)} | target: {modes_with_map(K,mtg,Mm)}")
```