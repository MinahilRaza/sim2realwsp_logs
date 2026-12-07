HYPOTHESIS: The 2-step action delay plus the 1.2-1.4x stronger arm response turn the policy's high-gain arm feedback into a limit cycle of about 7 steps. The saved edit damps it in the reach but leaves the hold phase at the stability margin, because its output compensation uses gains averaged over phases and the policy's gains are highest in the hold.

Run 15 shows the edit isn't finished, by the criterion I set beforehand. On training hold states the median radius is 0.991 with 41% above 1 (lift 0.989 and 38%, grasp 0.937 and 7%). So "no state above 1" in run 10 and 11 was true only of reach states, t=12-60. On target-recorded states hold looks better (0.946, 5% above 1), but those were visited while shaking, where tanh units are partly saturated and gains are lower. A calmed arm will sit in train-like rest states, so the training figures are the relevant ones. At delay 3 the saved edit fails outright in hold (85% above 1).

The original's hold radius is 1.352, so the edit is still a large improvement. Held-phase command changes also drop from 0.789 to 0.111 per step on training states and from 0.411 to 0.158 on target states.

S was computed from Kv and Kq averaged over reach, grasp and late, yet Kq on joint 2 rises from -88 to -122 and Kv on joint 0 from -2.0 to -5.3 by the late phase. The kinematic Jacobian also changes by 15%. Compensation should come from the phase that needs precision and doesn't saturate, at the cost of some reach speed.

I first identify the critical mode (period, joints) and then run counterfactuals on the same states: late-phase S, late-phase S and Jacobian, and the saved edit without lead, without the pending term and with alpha_v=0. If the late-phase S doesn't clearly lower the hold fraction, averaging isn't the cause and I need the mode analysis to say what is.

```python
def specmode(o0,P,d):
    phi,beta,c,e=P[:4]; Kq,Kv,Ka=gains(o0); I=np.eye(7); K=np.hstack([Kq,Kv+Ka/0.05,-Ka/0.05]); n=21+7*d; M=np.zeros((n,n)); M[:7,:7]=I; M[:7,7:14]=c*I; M[7:14,7:14]=phi*I; M[14:21,7:14]=I
    M[:7,n-7:]=e*I; M[7:14,n-7:]=beta*I; M[21:28,:21]=K
    for k in range(1,d): M[21+7*k:28+7*k,21+7*(k-1):28+7*(k-1)]=I
    ev,vec=np.linalg.eig(M); sel=(np.abs(ev.imag)>1e-6)|(ev.real<0); k=np.argmax(np.abs(ev)*sel); p=np.abs(vec[:7,k]); return np.abs(ev[k]),2*np.pi/max(abs(np.angle(ev[k])),1e-6),p/p.sum()
def phase_states(o,n,lo,hi,seed): rg=np.random.default_rng(seed); return o[rg.integers(0,o.shape[0],n),rg.integers(lo,hi,n)]
PH={'reach':(12,60),'grasp':(70,110),'lift':(110,160),'hold':(160,480)}
TS={(nm,p):phase_states(o,90,*PH[p],seed=7+j) for j,p in enumerate(PH) for nm,o in (('train',tro),('target',tgo))}
def allphase(tag,N):
    global W,Jk
    W=N; out=[]
    for (nm,p),SS in TS.items():
        Jk=Jk_reach if p=='reach' else Jk_late
        r=np.array([spec(s,P_tg,2)[0] for s in SS]); out.append('%s %s %.3f/%.2f'%(nm[:2],p,np.median(r),(r>1).mean()))
    W=Wsave; Jk=Jk_reach; print('%-30s median/frac>1:'%tag,' | '.join(out))
# 1) critical mode on train hold states with the saved edit
W=sv; Jk=Jk_late; mm=[specmode(s,P_tg,2) for s in TS[('train','hold')]]; W=Wsave; Jk=Jk_reach
ab=np.array([x[0] for x in mm]); per=np.array([x[1] for x in mm]); part=np.array([x[2] for x in mm]); u=ab>1
print('saved edit, train hold: unstable frac %.2f | period median %.1f (unstable ones %.1f) | joint participation all %s unstable %s'%(u.mean(),np.median(per),np.median(per[u]) if u.any() else np.nan,np.round(part.mean(0),2),np.round(part[u].mean(0),2)))
# 2) counterfactual edits, constants from the late phase (train states only) instead of the three-phase average
rng=np.random.default_rng(0); Jl=np.array([fdjac(s)[:7] for s in sample(tro,150,110,400)]); KvL=Jl[:,:,31:38].mean(0)
def Dmat(jk): Dn=np.zeros((60,7)); Dn[10:17]=np.eye(7); Dn[17:24]=-np.diag(np.sin(qbar)); Dn[24:31]=np.diag(np.cos(qbar)); Dn[kin]=jk; return Dn
KqL=(Jl@Dmat(Jk_late)).mean(0)
def build3(Kv_,Kq_,jk,av=av_p,lead=True,pending=True):
    N={k:W[k].astype(float).copy() for k in NAMES}; Wv=W['W0'][:,V].astype(float); Wa=W['W0'][:,AC].astype(float); newV=av*Wv
    if lead: newV=newV+((W['W0']/std[None])@Dmat(jk))*tau_v*std[None,V]
    N['b0']=N['b0']-Wv@(mn[V]/std[V])+newV@(mn[V]/std[V])-Wa@(mn[AC]/std[AC]); N['W0'][:,V]=newV; N['W0'][:,AC]=0
    Sm=rho*np.linalg.inv(np.eye(7)-(1-av)*Kv_*G_tr-(rho*Kq_*pend if pending else 0)); N['W2'][:7]=Sm@W['W2'][:7]; N['b2'][:7]=Sm@W['b2'][:7]; return N
var3={'saved (avg S, reach D)':sv,'late S, reach D':build3(KvL,KqL,Jk_reach),'late S, late D':build3(KvL,KqL,Jk_late),'saved, alpha_v=0':build3(Kbar,Kqbar,Jk_reach,av=0.0),'saved, no lead':build3(Kbar,Kqbar,Jk_reach,lead=False),'saved, no pending':build3(Kbar,Kqbar,Jk_reach,pending=False)}
for nm,N in var3.items(): allphase(nm,N)
def err(N):
    a=np.clip(policy_forward(N,tro.reshape(-1,60))[5].reshape(100,500,8),-1,1); return [round(float(np.sqrt(((a[:,lo:hi,:7]-np.clip(rho*refT[:,lo:hi,:7],-1,1))**2).mean())),3) for lo,hi in ((2,75),(75,110),(110,490))]
print('t+2 err reach/grasp/late:',{k:err(N) for k,N in var3.items()})
open('/work/notes.md','a').write('\n- Run 15: saved edit NOT stable enough in hold: train hold states radius median 0.991, 41% >1 (lift 38%, grasp 7%); target-recorded 5%. Delay 3: 85% >1 in hold. Earlier "frac>1 = 0" was reach states only (t12-60). Run 16: late-phase constants.\n')
```