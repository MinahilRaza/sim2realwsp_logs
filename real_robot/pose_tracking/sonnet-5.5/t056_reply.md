HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the remaining static error is the policy's aiming bias with the body frozen (tip about 2 cm high, short at full reach).

On chained new goals the oscillation fix lifts the target surrogate from 12/150 to 134/150, the error gain to 145, and either aim correction to 149-150, with no added body-clearance problems. The constant virtual goal 1.5 cm lower does at least as well as the body-command compensation here, is simpler, and leaves no extra feedback loop through the body outputs. Goal 0, at 0.97 m reach, sits right at the 5 cm limit. I will look at its error vector and that of other near-full-reach goals under these candidates, to see whether a short reach along x is a general pattern worth correcting or something particular to goal 0.

```python
def far_goals(n, rng, rmin=0.9):
    out=[]
    while len(out)<n:
        q=rng.uniform([-1.6,-2.2,0.0,-0.5,-0.7,-1.0],[1.6,0.2,0.9,0.5,0.7,1.0], size=(20000,6))
        p=fk_batch(np.c_[q,np.zeros(len(q))]); r=np.linalg.norm(p-sh,axis=1)
        ok=(r>rmin)&(p[:,0]>0.4)&(p[:,2]>-0.2)&(p[:,2]<0.7)
        out+=list(p[ok][:n-len(out)])
    return np.array(out)
Gf=far_goals(100, np.random.default_rng(11))
K5=edit_vgoal(E15,(0,0,-0.015)); K3=edit_vgoal(E13,(0,0,-0.015))
rf=np.random.default_rng(3).integers(0,100,100)
for lab,W in [('K3',K3),('K5',K5)]:
    ini=make_init(init_tr, Gf, rf)
    o=simulate_tr(W, init=ini, idx=np.arange(100), noise=0.0); w=slice(350,400)
    e=Gf-fk_batch(np.c_[o['Q'][w].mean(0),np.zeros(100)]); r=np.linalg.norm(Gf-sh,axis=1); u=(Gf-sh)/r[:,None]; er=(e*u).sum(1)
    for lo,hi in [(0.9,0.93),(0.93,0.96),(0.96,0.99),(0.99,1.2)]:
        m=(r>=lo)&(r<hi)
        if m.sum(): print(lab, f'reach {lo}-{hi} n={m.sum():2d} succ {score_tr(o)[m].sum():2d} med|e| {np.median(np.linalg.norm(e[m],axis=1)):.3f} radial med {np.median(er[m]):.3f} mean e {np.round(e[m].mean(0),3)} med e {np.round(np.median(e[m],0),3)}')
    o4=simulate_tr(W, init=init_tg, idx=np.arange(4), noise=0.0)
    e4=init_tg['tgt'][:4]-fk_batch(np.c_[o4['Q'][w].mean(0),np.zeros(4)])
    print(lab,'four-goal error vectors', np.round(e4,3).tolist())
```