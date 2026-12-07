HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the high-gain feedback directions of the policy into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command open.

The checks exposed a weakness in the full 7x7 singular-direction map. Joint 1 is saturated during descent (pre-clip up to 2.4), and mixing it leaks about −0.4 into joint 0 and some into joints 4 and 5. That shifts the approach path by 4-11 mm, while per-joint scaling shifts it by only 2 mm. The gripper command is right on calm states: negative in approach and about +1 in hold, so it opens only through oscillation. Joint 1 has low gain (Kq of 8, below the limit of 13) and does not need changing. So I will restrict the singular-direction detuning to the other six joints and leave the joint 1 row untouched. I will evaluate stability with saturated rows correctly set to zero gain, plus the manifold shift and speed. The expectation is a 2 mm class shift and radius below about 0.96.

```python
idx=[0,2,3,4,5,6]
K6=Kmean[np.ix_(idx,idx)]; U6,s6,_=np.linalg.svd(K6); print('sv6',s6.round(1))
def M6(Kc):
    M=np.eye(7); M[np.ix_(idx,idx)]=U6@np.diag(np.minimum(1,Kc/s6))@U6.T; return M
outs={k:policy_forward(Wo,T['obs'][succ,t])[5] for k,(t,h) in phases.items()}
def modes2(k,M,d,g=1.0,sat=True):
    Kq,Kv,Ka=[m[:,:7] for m in KK[k]]; out=[]
    for i in range(len(Kq)):
        P=M.copy()*g
        if sat:
            # saturated rows (new output) -> zero gain
            P[np.abs(M@outs[k][i][:7])>1]=0
        ev=np.linalg.eigvals(loopmat(P@Kq[i],P@Kv[i],P@Ka[i],d)); per=np.where(np.abs(np.angle(ev))>1e-3,2*np.pi/np.maximum(np.abs(np.angle(ev)),1e-9),1e9)
        m=per<60; out.append(np.abs(ev[m]).max() if m.any() else 0.)
    return np.array(out)
def tab2(nm,M):
    print('%-12s'%nm,' '.join('%.3f/%.3f'%(np.median(modes2(k,M,3)),np.percentile(modes2(k,M,3),90)) for k in phases),
      '| frac>1.005 sat: d3 %.2f d3*1.3 %.2f d4 %.2f d2 %.2f d0 %.2f'%tuple(np.concatenate([modes2(k,M,d,g) for k in phases]).__gt__(1.005).mean() for d,g in [(3,1),(3,1.3),(4,1),(2,1),(0,1)]),
      'hold-only unsat d3 %.2f d4 %.2f'%tuple(np.concatenate([modes2(k,M,d,1.,False) for k in ('hold150','hold300','hold450')]).__gt__(1.005).mean() for d in (3,4)))
for nm,M in [('orig',np.eye(7)),('uniform.25',.25*np.eye(7)),('perjoint13',np.diag(S_pj)),('perjoint10',np.diag(S10)),('Msv13',Msv(13)),('Msv10',Msv(10)),('M6_13',M6(13)),('M6_10',M6(10)),('M6_8',M6(8))]: tab2(nm,M)
for nm,M in [('perjoint13',np.diag(S_pj)),('M6_13',M6(13)),('M6_10',M6(10)),('M6_8',M6(8))]: print(nm,{k:shift(M,k).mean(0).round(2).tolist() for k in ['reach45','near70','desc82','hold300']},'slow',[round(float(slowM(k,M)),2) for k in ['reach20','reach45','near70']])
print('M6_10\n',M6(10).round(2))
```