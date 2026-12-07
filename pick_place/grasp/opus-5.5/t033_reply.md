HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. The policy needs to either close earlier or wait at grasp height until finger contact, and its only built-in "wait" signal is finger velocity, which fix A recalibrates.

The a7 pre-activation rises slowly through the approach (median -0.6 at 25 steps before contact, crossing 0 about 7 steps before contact), but it also hovers near 0 during the carry and release (median -0.17) and during hover. A plain a7 bias shift would close earlier but also delay the release, which the slow gripper already makes later, so I'm setting that option aside. To test whether fix A produces a sustained wait rather than a one-step deviation, I'll construct kinematically consistent hypothetical states from each target episode's final-close onset. The fingers close at the target rate until a contact width of 0.047 m and then stop, while the hand descends at the training rate of ~2 mm/step: joint positions via the Jacobian pseudo-inverse, eef and carton-relative position recomputed by FK, carton static. On each state I'll compare the original and fix-A policies' two-step-averaged intent. Fix A passes if it shows no carry (dy small) and no lift while the fingers close, then lift/carry once they stop. If it carries before contact anyway, it is insufficient on its own.

```python
from scipy.spatial.transform import Rotation as Rot
def construct_seq(o, n=24, w_contact=0.047, rate=0.0024, v_f=-0.0206, descend=0.002):
    seq=[]; q=o[14:21].copy(); milk=o[7:10].copy()
    R=Rot.from_quat(o[52:56]).as_matrix()
    w=o[60]-o[61]
    Jq=jac_batch(q[None])[0]; dq=np.linalg.pinv(Jq)@np.array([0,0,-descend])   # per step
    qd=dq*20.0
    for i in range(n):
        s=o.copy()
        qi=q+i*dq; pos,_=fk_batch(qi[None],TOOL,BASE); pos=pos[0]
        posp,_=fk_batch((qi-dq)[None],TOOL,BASE); posp=posp[0]
        s[14:21]=qi; s[21:28]=np.cos(qi); s[28:35]=np.sin(qi); s[35:42]=qd; s[42:49]=0
        s[49:52]=pos; s[0:3]=R.T@(milk-posp)
        wi=max(w-i*rate,w_contact); moving=(w-i*rate)>w_contact
        s[60]=wi/2; s[61]=-wi/2; s[62]=v_f if moving else 0; s[63]=-v_f if moving else 0
        seq.append(s)
    return np.array(seq)
def eval_seq(Wt, seq):
    d,a7=intent_of(seq,Wt)
    d2=(d[:-1]+d[1:])/2
    return d2, a7
# final close onset in target: first t after approach where a7 +1 sustained 4 steps
def final_close(A,e,start=30):
    a=A[e,:,7]
    for t in range(start,450):
        if (a[t:t+4]>0).all(): return t
summ=[]
for e in range(20):
    t0=final_close(A_tg,e)
    seq=construct_seq(O_tg[e,t0])
    nclose=int(np.ceil(((O_tg[e,t0,60]-O_tg[e,t0,61])-0.047)/0.0024))
    for nm,Wt in [('orig',W_orig),('A',WA)]:
        d2,a7=eval_seq(Wt,seq)
        pre=d2[:max(nclose-1,1)]; post=d2[nclose:nclose+6]
        summ.append((tg_seed[e],nm,t0,nclose,(pre[:,1]>10).mean().round(2),(pre[:,2]>3).mean().round(2),pre[:,1].mean().round(1),pre[:,2].mean().round(1),post[:,1].mean().round(1),post[:,2].mean().round(1),(a7[:nclose]<0).mean().round(2)))
dfs=pd.DataFrame(summ,columns=['seed','W','t0','n_close','frac_carry_pre','frac_lift_pre','dy_pre','dz_pre','dy_post','dz_post','frac_a7open_pre'])
print(dfs.pivot_table(index='seed',columns='W',values=['frac_carry_pre','frac_lift_pre','dy_pre','dz_pre','dy_post','dz_post']).round(2).to_string())
print(dfs.groupby('W')[['frac_carry_pre','frac_lift_pre','dy_pre','dz_pre','dy_post','dz_post','frac_a7open_pre']].mean().round(2))
```