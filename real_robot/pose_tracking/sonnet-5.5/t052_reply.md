HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the standing misses are the policy's own aiming bias with the body frozen, largest near full reach.

Feeding the body-command history the real, nominal body values makes accuracy much worse (new-goal success falls from 159-172 to 80-106), so that idea is rejected. The policy evidently uses those history values as part of its learned computation and should be left alone. A remaining physical candidate is that the arm stays high by an amount tied to how much body lowering or pitching the policy asks for but never gets. I will correlate the static error vector with the commanded body pitch, roll and height over the diverse recorded training rollouts and the new goals; without a clear relation I will not add any aim correction.

```python
w=slice(350,400)
o=simulate_tr(E13, init=init_new, idx=np.arange(200), noise=0.0)
tipf=fk_batch(np.c_[o['Q'][w].mean(0),np.zeros(200)]); e=Gn-tipf
am=np.clip(o['A'][w].mean(0)[:,6:],-1,1)
h_cmd=0.35+0.5*(am[:,2]+1)*0.17
print('commanded height pct', np.round(np.percentile(h_cmd,[5,25,50,75,95]),3), 'pitch a pct', np.round(np.percentile(am[:,0],[5,50,95]),2))
feats={'a_pitch':am[:,0],'a_roll':am[:,1],'drop(0.52-h)':0.52-h_cmd,'goal x':Gn[:,0],'goal y':Gn[:,1],'goal z':Gn[:,2],'reach':np.linalg.norm(Gn-sh,axis=1)}
print('correlation with err x,y,z (goal - tip):')
for k,v in feats.items():
    print(f"  {k:14s}", np.round([np.corrcoef(v,e[:,j])[0,1] for j in range(3)],2))
# recorded training data (diverse library goals, recorded errors)
am_r=np.clip(acts[:,6:],-1,1); h_r=0.35+0.5*(am_r[:,2]+1)*0.17
print('recorded train: corr err_z with drop', np.round(np.corrcoef(0.52-h_r,errs_rec[:,2])[0,1],2), 'with pitch', np.round(np.corrcoef(am_r[:,0],errs_rec[:,2])[0,1],2), 'with reach', np.round(np.corrcoef(np.linalg.norm(goals_b-sh,axis=1),errs_rec[:,2])[0,1],2))
for lo,hi in [(-1,0.01),(0.01,0.08),(0.08,0.14),(0.14,0.18)]:
    m=((0.52-h_cmd)>=lo)&((0.52-h_cmd)<hi)
    if m.sum(): print(f'drop {lo}-{hi}: n={m.sum()} mean err z {e[m,2].mean():+.3f} err x {e[m,0].mean():+.3f}')
```