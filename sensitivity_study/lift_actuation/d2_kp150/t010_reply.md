HYPOTHESIS: The policy's high-gain joint-velocity feedback (joints 2, 4, 6 and 0) becomes a limit cycle with a period near 7 steps under the target's 2-step delay and 1.2-1.4x stronger arm. The repair is to make the velocity and position inputs account for the 2-step dead time and to restore the intended speed at the outputs.

Run 9 supports the form with reservations. At alpha 0.25 with compensation, the median target-plant radius falls from 1.274 to 0.992 (train states) and 1.112 to 0.961 (target states). Without output compensation it stays at 1.115/1.066, so both halves are needed. Against that:
- **Still unstable in part:** 45% and 21% of states remain above 1.
- **Reach:** the rms error against rho times the averaged original action rises from 0.121 to 0.156, though late error drops from 0.439 to 0.131.
- **Kv spread:** small for joints 2 and 4 (about 20-35%), but comparable to the mean for joints 1, 3 and 5, so one averaged S is only approximate there. I had named a large spread as a reason to reject, and it is partly present.
- **Gripper:** sign agreement falls to 0.85, because the W0 velocity columns also feed row 7.

Four strengths have been tried so far, and I don't want to choose alpha from those scores. The plant fixes it: the share of v(t) surviving to execution is phi^2 = 0.126. The measured-velocity lead for positions is c(1+phi), about 0.042 s, and the pending actions contribute 0.0108 rad per unit, which enters S through Kq. I build that variant from these constants and run the same checks beside the earlier ones, plus per-joint error and gripper agreement by phase. A worse radius or a shifted closing time would count against it.

```python
phi,beta,c,e=P_tg[:4]
av_p=phi**2; tau_v=c*(1+phi); pend=2*e+c*beta
print('physical constants: alpha_v=phi^2 %.3f | position lead tau_v %.4f s | pending action displacement %.4f rad/unit'%(av_p,tau_v,pend))
qbar=tro[:,5:110,10:17].mean((0,1))
D=np.zeros((60,7))                       # d obs / d q at the nominal configuration
D[10:17]=np.eye(7); D[17:24]=-np.diag(np.sin(qbar)); D[24:31]=np.diag(np.cos(qbar)); D[kin]=Jk
# policy position gain through all configuration-dependent inputs, train states only (no clipping), same seeds/states as Kbar
rng=np.random.default_rng(0); KQ=[]
for nm,(lo,hi) in (('reach',(5,75)),('grasp',(75,110)),('late',(110,400))):
    J=np.array([fdjac(s)[:7] for s in sample(tro,150,lo,hi)]); kq=J@D; KQ.append(kq.mean(0))
    print('Kq diag',nm,np.round(kq.mean(0).diagonal(),1),'std',np.round(kq.std(0).diagonal(),1),' Kq*pend diag',np.round(kq.mean(0).diagonal()*pend,2))
Kqbar=np.mean(KQ,0)
def build2(av=av_p,aa=0.0,lead=True,pending=True):
    N={k:W[k].astype(float).copy() for k in NAMES}
    Wv=W['W0'][:,V].astype(float); Wa=W['W0'][:,AC].astype(float)
    newV=av*Wv
    if lead: newV=newV+((W['W0']/std[None])@D)*tau_v*std[None,V]       # position inputs read at q + tau_v * v
    # x_v=(v-mean)/std ; desired contribution is proportional to raw v, so keep the original one at v=0
    N['b0']=N['b0']-Wv@(mn[V]/std[V])+newV@(mn[V]/std[V])-Wa@(mn[AC]/std[AC])+aa*Wa@(mn[AC]/std[AC])
    N['W0'][:,V]=newV; N['W0'][:,AC]=aa*Wa
    Smat=rho*np.linalg.inv(np.eye(7)-(1-av)*Kbar*G_tr-(rho*Kqbar*pend if pending else 0)-(Kqbar*tau_v*G_tr*0))
    N['W2'][:7]=Smat@W['W2'][:7]; N['b2'][:7]=Smat@W['b2'][:7]
    return N
cands={'original':{k:W[k].astype(float) for k in NAMES},'alpha0.25 comp (run 9)':build(0.25,0.25),'phys, no lead, no pending':build2(lead=False,pending=False),'phys, lead, no pending':build2(pending=False),'phys, lead + pending':build2()}
def clos_time(a7): # first step from which a7>0 for 5 consecutive steps
    pos=a7>0; r=np.full(a7.shape[0],-1)
    for i in range(a7.shape[0]):
        for t in range(40,a7.shape[1]-5):
            if pos[i,t:t+5].all(): r[i]=t; break
    return r
a7o=tr['actions'][...,7].astype(float); c0=clos_time(a7o)
for nm,N in cands.items():
    print('\n==',nm); check(N,nm); rep2(nm,N)
    raw=policy_forward(N,tro.reshape(-1,60))[5].reshape(100,500,8); a=np.clip(raw,-1,1)
    for lab_,(lo,hi) in (('reach',(2,75)),('grasp',(75,110)),('late',(110,498))):
        r=np.clip(rho*refT[:,lo-2:hi-2,:7],-1,1); print('  %-5s per-joint rms err %s | gripper sign agree %.3f, vs 5-step averaged sign %.3f'%(lab_,np.round(np.sqrt(((a[:,lo:hi,:7]-r)**2).mean((0,1))),2),(np.sign(a[:,lo:hi,7])==np.sign(a7o[:,lo:hi])).mean(),(np.sign(a[:,lo:hi,7])==np.sign(refT[:,lo-2:hi-2,7])).mean()))
    c1=clos_time(a[...,7]); ok=(c0>0)&(c1>0); print('  sustained-close step, orig vs edited (train obs): median shift %.1f, 10/90 pct %s, missing %d (orig missing %d)'%(np.median(c1[ok]-c0[ok]),np.quantile(c1[ok]-c0[ok],[.1,.9]),(c1<0).sum(),(c0<0).sum()))
open('/work/notes.md','a').write('''
## after run 9/10
- Period test passed: predicted 7.1 steps (delay+gain), observed 7.5 in joints 0,2,5 (12 in 4,6). Delay only 1.158, delay+gain 1.274 radius (train states).
- Linear model also calls healthy training loop unstable (74% of train states, period 2.3 = train chatter), so radius>1 = limit cycle, not failure.
- Velocity feedback (W0 joint_vel columns) is the main pathway (drop: 1.274->1.147), not sufficient alone.
- Run 9: W0 vel/acc columns x alpha + output compensation S on rows 0-6; 4 fixed strengths compared; Kv spread large in joints 1,3,5; gripper sign agreement drops to ~0.85.
- alpha should come from the plant (phi^2=0.126), not from picking among the scores. Run 10 builds that variant.
''')
```