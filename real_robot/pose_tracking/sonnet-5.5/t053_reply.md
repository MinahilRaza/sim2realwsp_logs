HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the standing error is the arm counting on body motion it commands but never gets, because the body is frozen.

The relation is strong and has the geometrically right sign for all three body commands. Commanded nose-down pitch goes with the tip staying high (correlation -0.78 on new goals, -0.92 on recorded training data), commanded height drop likewise (-0.54 and -0.70), and commanded roll goes with a sideways error (-0.82). That is evidence of a physical cause, though correlation alone does not say how to correct it. I will compute the displacement each rollout's body command would have produced at the fingertip, compare it with the actual error, and check causally how the static error moves when single body entries in the action history are perturbed.

```python
def body_disp(am, p):
    th=0.18*am[:,0]; ph=0.2*am[:,1]; h=0.35+0.085*(am[:,2]+1)
    n=len(am); D_=np.zeros((n,3))
    for i in range(n):
        cth,sth,cph,sph=np.cos(th[i]),np.sin(th[i]),np.cos(ph[i]),np.sin(ph[i])
        Ry=np.array([[cth,0,sth],[0,1,0],[-sth,0,cth]]); Rx=np.array([[1,0,0],[0,cph,-sph],[0,sph,cph]])
        D_[i]=Ry@Rx@p[i]-p[i]+np.array([0,0,h[i]-0.52])
    return D_
Dl=body_disp(am, tipf)
print('new goals: commanded-body tip displacement mean', np.round(Dl.mean(0),3), 'std', np.round(Dl.std(0),3))
for j,ax in enumerate('xyz'):
    print(f"  err_{ax} vs disp_{ax}: corr {np.corrcoef(Dl[:,j],e[:,j])[0,1]:.2f} ratio(through origin) {np.dot(Dl[:,j],e[:,j])/np.dot(Dl[:,j],Dl[:,j]):.3f}")
Dr=body_disp(am_r, goals_b-errs_rec)
for j,ax in enumerate('xyz'):
    print(f"  recorded err_{ax} vs disp_{ax}: corr {np.corrcoef(Dr[:,j],errs_rec[:,j])[0,1]:.2f} ratio {np.dot(Dr[:,j],errs_rec[:,j])/np.dot(Dr[:,j],Dr[:,j]):.3f}")
# causal check: shift one body entry of the action history as read by the network, see static error change
def shift_body_read(W, idx_body, delta):
    W={k:v.copy() for k,v in W.items()}
    cols=[150+9*m+6+idx_body for m in range(10)]
    W['b0']=W['b0']+W['W0'][:,cols].sum(1)*delta
    return W
def static_err(W, init, idx):
    o=simulate_tr(W, init=init, idx=idx, noise=0.0)
    return init['tgt'][idx]-fk_batch(np.c_[o['Q'][w].mean(0),np.zeros(len(idx))])
idx=np.arange(0,200,2)
e0=static_err(E13, init_new, idx)
for k,name in enumerate(['pitch','roll','height']):
    for dlt in (-0.2,0.2):
        e1=static_err(shift_body_read(E13,k,dlt), init_new, idx)
        ok=np.linalg.norm(e1-e0,axis=1)<0.15
        print(f"read {name} command {dlt:+.1f}: mean change in err (goal-tip) {np.round((e1-e0)[ok].mean(0),4)}  med|err| {np.median(np.linalg.norm(e1,axis=1)):.3f} (base {np.median(np.linalg.norm(e0,axis=1)):.3f})")
```