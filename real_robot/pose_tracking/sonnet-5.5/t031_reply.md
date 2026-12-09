HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz; joint friction hides it only where ripples happen to die out.

The stick-slip variant does not buy much: it cannot reproduce el1 staying completely frozen on goal 0 without hurting the moving data, so I will not rely on it. I will treat the friction-free per-joint model as a deliberately pessimistic target test bed, with a mild play term as a second variant. Before using the training surrogate as the "no harm" check I need to see why it succeeds 65 times against 94 recorded. I will split its failures into distance and speed and compare late speeds per rollout with the record.

```python
def late_rec(i):
    n=tr['length'][i]; d,v,e=dist_speed(tr,i); 
    return (d[350:400], v[350:400]) if n>=400 else (None,None)
otr = simulate(W0orig,'tr',init_tr,T=400,noise=1.0)
w=slice(350,400)
fd = ~(otr['D'][w]<0.05).all(0); fs = ~(otr['S'][w]<0.20).all(0)
rd=np.array([ (late_rec(i)[0]<0.05).all() if late_rec(i)[0] is not None else False for i in range(100)])
rs=np.array([ (late_rec(i)[1]<0.20).all() if late_rec(i)[0] is not None else False for i in range(100)])
print('sim fail dist', fd.sum(), 'speed', fs.sum(), '| rec fail dist', (~rd).sum(), 'speed', (~rs).sum())
rv_=np.array([late_rec(i)[1].mean() if late_rec(i)[0] is not None else np.nan for i in range(100)])
print('late speed mean sim', np.round(otr['S'][w].mean(),3), 'rec', np.round(np.nanmean(rv_),3), 'median sim', np.median(otr['S'][w].mean(0)), 'rec', np.nanmedian(rv_))
# joint velocity ripple per joint, sim vs rec
rq_std=np.nanmean([tr['arm_qd'][i,350:400].std(0) for i in range(100) if tr['length'][i]>=400],0)
sq_std=np.diff(otr['Q'][w],axis=0).std(0).mean(0)/0.02
print('late joint vel std rec', np.round(rq_std,3), '\n                 sim', np.round(sq_std,3))
# open-loop check of training joint model on late (small) motions
def tr_open(i, a=300, b=400):
    n=tr['length'][i]
    if n<b: return None
    wn=np.array([p[0] for p in pdfit]); z=np.array([p[1] for p in pdfit])
    o,ov=[],[]
    q=tr['arm_q'][i,a].astype(float); v=tr['arm_qd'][i,a].astype(float)
    for k in range(a+1,b):
        r0=tr['reference_q'][i,k-1]; r1=tr['reference_q'][i,k]
        for s in range(10):
            r=r0+(r1-r0)*s/10; v=v+0.002*(wn**2*(r-q)-2*z*wn*v); q=q+0.002*v
        o.append(q.copy()); ov.append(v.copy())
    return np.array(ov), tr['arm_qd'][i,a+1:b]
res=[tr_open(i) for i in range(100)]
res=[r for r in res if r is not None]
sv=np.concatenate([r[0] for r in res]); rv2=np.concatenate([r[1] for r in res])
print('late open-loop: sim qd std', np.round(sv.std(0),3), 'rec', np.round(rv2.std(0),3), 'R2', np.round(1-((sv-rv2)**2).mean(0)/(rv2**2).mean(0),2))
```