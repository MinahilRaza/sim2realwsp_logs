HYPOTHESIS: The target plant's 2-step action delay (plus about 0.7× joint response) makes the policy's velocity/acceleration damping act too late. This leaves lightly damped 1.5–2.5 Hz arm modes, whose velocity swings both shake the held cube and leak into the gripper output, causing early, high grasps.

Run 51 separated the feedback paths in the validated loop model. Removing velocity feedback makes the target loop marginal (ρ = 1.00), removing acceleration feedback worsens the 2.15 Hz mode (|z| 0.97), and halving position gain alone barely moves the 2.5 Hz mode. So the ringing comes from the delayed damping path, not from the position stiffness. Uniformly reducing arm output strength (g = 0.6–0.8) is the only simple change that removes the 1.3–2.5 Hz modes. It costs speed: the slow mode goes from 67 to about 100 steps at g = 0.7, still well within 500 steps. Next I quantify the mechanism I care about, using the linear model driven by white action noise (the policy's own chatter). I compute the stationary variance of the gripper-output fluctuation produced by arm velocities and accelerations. I do this for training, original-target and reduced-gain target loops, split into low frequencies (the sustained swings that cause early closing) and high frequencies. If g ≈ 0.7 brings target low-frequency a7 fluctuation back near the training level, gain reduction addresses both failure paths. I'm also saving notes.

```python
import scipy.linalg as sla
def build_M(K, models, g=1.0):
    Kq,Kv,Ka=[k[:7] for k in K]; na,nb=4,6
    n=7+7*na+7*(nb-1)
    iq=lambda j:j; iv=lambda i,j:7+7*i+j; ia=lambda L,j:7+7*na+7*(L-1)+j
    Arow=np.zeros((7,n))
    for k in range(7):
        for j in range(7):
            Arow[k,iq(j)]+=Kq[k,j]; Arow[k,iv(0,j)]+=Kv[k,j]+Ka[k,j]*cacc[0]; Arow[k,iv(1,j)]+=Ka[k,j]*cacc[1]
    Arow*=g
    M=np.zeros((n,n)); B=np.zeros((n,7))   # disturbance d added to actions a[t] (scaled by g: chatter is part of policy output)
    for j in range(7):
        al,be,_=models[j]
        Vn=np.zeros(n); 
        for i in range(na): Vn[iv(i,j)]+=al[i]
        Vn+=be[0]*Arow[j]
        for L in range(1,nb): Vn[ia(L,j)]+=be[L]
        M[iv(0,j)]=Vn; B[iv(0,j),j]=be[0]*g
        M[iq(j)]=np.eye(n)[iq(j)]+cdq[0]*Vn; M[iq(j),iv(0,j)]+=cdq[1]; B[iq(j),j]=cdq[0]*be[0]*g
        for i in range(1,na): M[iv(i,j),iv(i-1,j)]=1
        M[ia(1,j)]=Arow[j]; B[ia(1,j),j]=g
        for L in range(2,nb): M[ia(L,j),ia(L-1,j)]=1
    return M,B,iv
def a7_fluct(K, models, g):
    M,B,iv=build_M(K,models,g)
    if max(abs(np.linalg.eigvals(M)))>=1: return None
    # a7 velocity/acc contribution: c x
    n=M.shape[0]; c=np.zeros(n)
    Kq,Kv,Ka=K
    for j in range(7): c[iv(0,j)]+=Kv[7,j]+Ka[7,j]*cacc[0]; c[iv(1,j)]+=Ka[7,j]*cacc[1]
    # frequency response power split low (<3Hz) vs high
    fr=np.linspace(0.01,10,400); P=[]
    for f in fr:
        z=np.exp(1j*2*np.pi*f*0.05)
        H=c@np.linalg.solve(z*np.eye(n)-M,B)
        P.append(np.sum(np.abs(H)**2))
    P=np.array(P); lo=P[fr<3].sum()/len(fr)*10; hi=P[fr>=3].sum()/len(fr)*10
    return round(lo,4), round(hi,4)
for g in [1.0,0.8,0.7,0.6]:
    print(f"g={g}: a7 vel/acc fluct power (low<3Hz, high) | train-plant {a7_fluct(Kpre,mtr,g)} | target-plant {a7_fluct(Kpre,mtg,g)}")
notes_add="""
## Session 2 findings (runs 41-51)
- Failure modes (run 41/45): ep2 grasped high on cube (cube 2.2cm below grip site) -> held at 0.836<0.84; ep1 high grasp, slipped out at end; ep4 never grasped; ep15 odd narrow grasp, dropped.
- Target grasps ~1cm higher on cube: rel_g (cube z - eef z at grasp) mean -0.010 target vs -0.002 train; close onset at rel -0.019 vs -0.008.
- Hold phase oscillation peak 1.4-1.7 Hz in target vs 8.6-10 Hz (chatter) in train; a_sat 0.15 vs 0.06 (run 42).
- Plant ID (ARX, run 44): target = 2-step dead time + weaker response: first-step dv 0.048 vs 0.087, steady-state v 0.11 vs 0.154 per unit action (~0.7x), slower rise. Consistent with kp halved (critically damped kp 25 vs 50; assumption from robosuite formula memory).
- Velocity misreading not main cause of early close (run 46: scaling v shifts onset ~1 step). Matched-geometry swap (run 47): same mean a7, but joint_vel swaps change a7 by sd 0.36 -> fluctuation-driven.
- Linear closed-loop model (run 49): policy Jacobians (finite diff) + kinematic Jacobian (data fit) + ARX plants reproduces train 8.75Hz chatter mode and target 1.5-2.5Hz modes (|z|~0.945 lightly damped).
- Run 50/51: anticipation Kv+=tau*Kq DESTABILIZES (tau .1 -> rho 1.56 train, 1.085 target). Kv*0 -> marginal; Ka*0 worse; Kq scaling doesn't fix 2.5Hz mode. Output gain g 0.6-0.8 removes oscillatory modes (slow mode 67->100 steps at g .7).
"""
open('/work/notes.md','a').write(notes_add)
```