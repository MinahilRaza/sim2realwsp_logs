HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag, and the standing misses from position-error feedback that is too weak with the body frozen.

The edits do not slow the motions. Median settling stays about 1.8-2.0 s and peak speed is the same or lower, and the training surrogate rises to 99/100 at gain 1.5. x2.0 fails by driving about a tenth of the goals to wrong places far from the target, so the margin to that boundary matters. My crude body-box clearance shows similar near-body counts for all moderate variants. I will now locate the boundary (gains 1.6 and 1.75) and check body clearance rollout by rollout against the original. I will also test newly generated goals and start poses that appear in neither data set, comparing the original policy in training with the candidates in both surrogates.

```python
# new random goals: fingertip positions of random joint configurations with the nominal body, in front/side and clear of the body
rng=np.random.default_rng(123)
def random_goals(n):
    out=[]
    while len(out)<n:
        q=rng.uniform([-1.8,-2.6,0.4,-1.0,-1.0,-1.0],[1.8,-0.4,2.6,1.0,1.0,1.0], size=(4000,6))
        p=fk_batch(np.c_[q,np.zeros(len(q))])
        # outside body box, above ground, reachable region used by the task
        ok=((np.abs(p[:,0])>0.6)|(np.abs(p[:,1])>0.35)|(p[:,2]>0.2))&(p[:,2]>-0.35)&(p[:,2]<0.75)&(p[:,0]>0.35)
        out+=list(p[ok][:n-len(out)])
    return np.array(out)
Gn=random_goals(200)
def make_init(base, goals, start_idx):
    init={k:v[start_idx].copy() for k,v in base.items()}
    init['tgt']=goals.copy()
    return init
start=rng.integers(0,100,200)
init_new=make_init(init_tr, Gn, start)
# make action history consistent with the starting pose (arm held)
def eval_new(W,label):
    o=sim_tg2(W, init=init_new, idx=np.arange(200)); s=score_t(o); d,v=tg_metrics(o)
    o3=simulate_tr(W, init=init_new, idx=np.arange(200)); s3=score_tr(o3); w=slice(350,400)
    c,g=clearance(o['Q']); c3,g3=clearance(o3['Q'])
    print(f"{label:14s} NEW goals: TARGET surr {s.sum():3d}/200 d med {np.median(d):.3f} v95 {np.percentile(v,95):.3f} | TRAIN surr {s3.sum():3d}/200 d med {np.median(o3['D'][w].mean(0)):.3f} | near body(<0.02) {(c<0.02).sum()}/{(c3<0.02).sum()}")
    return s,s3,c,c3
rn={}
for label,W in [('original',W0orig),('D',Dw),('D+err1.3',E13),('D+err1.5',E15),('D+err1.6',edit_err(1.6,Dw)),('D+err1.75',edit_err(1.75,Dw)),('C+err1.5',edit_err(1.5,C_['C lowpass6'])),('B+err1.5',edit_err(1.5,C_['B vel x0.25']))]:
    rn[label]=eval_new(W,label)
for label,W in [('D+err1.6',edit_err(1.6,Dw)),('D+err1.75',edit_err(1.75,Dw)),('C+err1.5',edit_err(1.5,C_['C lowpass6'])),('B+err1.5',edit_err(1.5,C_['B vel x0.25']))]:
    ev(W,label)
# per-rollout clearance on training goals: new near-body cases relative to original
c_o,_=clearance(res_t['original'][1]['Q'])
for lab in ['D+err1.3','D+err1.5']:
    c_e,_=clearance(res_t[lab][1]['Q'])
    worse=np.where((c_e<c_o-0.03)&(c_e<0.0))[0]
    print(lab,'train rollouts clearly closer to body than original:', [(int(i), round(float(c_o[i]),3), round(float(c_e[i]),3)) for i in worse])
```