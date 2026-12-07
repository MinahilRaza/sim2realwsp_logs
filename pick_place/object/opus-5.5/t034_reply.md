HYPOTHESIS: The target carton is about 3.7 cm shorter (centre 1.84 cm lower, top 3.7 cm lower). The policy's grasp descent is a fixed-depth motor program, with hand height in training of 0.938 ± 0.016 m at the close commit and almost no height feedback, so in the target it commits at the same absolute height, on or above the short carton's top.

The training trajectories show a descent profile tied to approach progress. The hand sinks slowly and then faster as it closes in on the carton horizontally, and the commit height is nearly independent of commit time (−0.18 mm/step). Height feedback is close to nil: the relative-position pathway (+0.3 mm/step per cm) is cancelled by the absolute pathway. The fix must therefore deepen the motor program itself, either by stronger descent drive during the approach or by delaying the commit while the pre-commit descent continues. To target it, I need to know which hidden units carry the approach descent and the close commit, and whether they are specific to the approach phase or shared with lift, carry and place. I'll compute each h1 unit's contribution to the commanded vertical motion and to the grip output across phases (approach 30 steps before commit, plunge, lift/carry, place), then list the dominant units and how selective each is for the approach.

```python
def phase_windows(d, e):
    a=d['actions'][e]; k=commit_idx(a[:,7]); pf=d['phase_first_step'][e]
    w={'approach':np.arange(max(k-30,5),k), 'plunge':np.arange(k,k+6)}
    if pf[2]>0: w['lift']=np.arange(pf[2],pf[2]+20)
    if pf[4]>0: w['place']=np.arange(max(pf[4]-15,0),pf[4]+5)
    return w
contrib={}; act_mean={}
for ph in ['approach','plunge','lift','place']: contrib[ph]=[]; act_mean[ph]=[]
for e in range(0,100,2):
    o=tr['obs'][e]; w=phase_windows(tr,e)
    for ph,ts in w.items():
        ts=ts[ts<499]; Ob=o[ts]
        x,p0,h0,p1,h1,out=policy_forward(W_orig,Ob)
        h1=np.asarray(h1)
        Jz=np.array([jac6(q)[2] for q in Ob[:,14:21]])  # (n,7)
        # vz contribution of unit j: sum_i Jz_i*0.05*W2[i,j]*h1_j
        cz=0.05*np.einsum('ni,ij,nj->nj',Jz,W_orig['W2'][:7],h1)
        contrib[ph].append(cz); act_mean[ph].append(h1)
C={ph:np.vstack(v) for ph,v in contrib.items()}; H={ph:np.vstack(v) for ph,v in act_mean.items()}
cap=C['approach'].mean(0); order=np.argsort(cap)
print('units driving descent in approach (most negative vz contribution, mm/step):')
for j in order[:12]:
    print(j, ' '.join(f'{ph}:{1000*C[ph][:,j].mean():+.2f}' for ph in C), '| h1 mean', ' '.join(f'{ph}:{H[ph][:,j].mean():+.2f}' for ph in H), '| W2grip %+.3f'%W_orig['W2'][7,j])
print('total vz per phase (mm/step):', {ph:round(1000*C[ph].sum(1).mean(),1) for ph in C})
```