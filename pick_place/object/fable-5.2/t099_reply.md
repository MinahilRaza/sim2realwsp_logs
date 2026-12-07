HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

Per episode, the interlock keeps the modelled fingers at 32.5–35.4 mm in every one of the 20 target approaches while the site is shallower than 1 cm. That clears the widest half-gap at which a failure touched the carton from above (29.7 mm, seed 4) by about 3 mm. In all ten failures the fingers then reach the recorded touch width only at 2.4–4.6 cm, and seed 8, which C3 aborts, becomes a normal approach. The per-episode "touch gap" is a noisy yardstick, though: for seeds 0 and 6 the recorded first movement happened at 32.8 mm, wider than their 21–22 mm grasp, so their classification is unreliable. On the tall training carton the interlock delays closure by about 1 cm (30 mm reached at a median 3.0 cm instead of 1.8 cm) with 2% aborts, so some effect on training success is possible.

The two parameters are now bounded by evidence on both sides. The width threshold must keep the dither above about 30 mm (hence at least 34–35 mm) but below 36 mm, where aborts climb to 8%. The release depth must be above the 1.53 cm failure touches but low enough to limit palm-first cases. Before saving, I check single-step side effects of the interlock on every recorded state in both environments, split by task phase: how often the gripper command flips and how much the arm actions change, with C3 alongside. The fix is acceptable if closing while holding the carton is essentially unchanged and arm actions change little.

```python
def phase_masks(d):
    E=d['obs'].shape[0]; obs=d['obs'].astype(np.float64); tt=np.tile(np.arange(500),(E,1))
    g=np.roll(d['phases'][:,:,1],1,axis=1); g[:,0]=False; pl=np.roll(d['phases'][:,:,4],1,axis=1); pl[:,0]=False
    fm=np.array([first_move(d,e) for e in range(E)])[:,None]
    rise=obs[:,:,9]-obs[:,5:6,9]
    M={'pre-contact':tt<fm,'hold near floor':g&(rise<0.02)&(tt>=fm),'hold lifted':g&(rise>=0.02)&(tt>=fm),'placed, hand free':pl&~g&(tt>=fm)}
    M['other']=~(M['pre-contact']|M['hold near floor']|M['hold lifted']|M['placed, hand free'])
    return obs,M
def side_effects(W,name):
    for d,nm_d in ((tr,'TRAIN '),(tg,'TARGET')):
        obs,M=phase_masks(d); X=obs.reshape(-1,64); ro=np.asarray(policy_forward(Worig,X)[5]); rn=np.asarray(policy_forward(W,X)[5])
        for k,m in M.items():
            m=m.reshape(-1); da=np.abs(np.clip(ro[m,:7],-1,1)-np.clip(rn[m,:7],-1,1))
            print('%s %-6s %-18s n %6d | close frac orig %.3f new %.3f | sign flips: close->open %.3f open->close %.3f | arm |d action| mean %.4f p95 %.3f'%(
                nm_d,name,k,m.sum(),(ro[m,7]>0).mean(),(rn[m,7]>0).mean(),((ro[m,7]>0)&(rn[m,7]<=0)).mean(),((ro[m,7]<=0)&(rn[m,7]>0)).mean(),da.mean(),np.percentile(da,95)))
WD=cand_D(0.013,0.035)
side_effects(WD,'D'); side_effects(Wc3,'C3')
# where does D flip close->open during holds? depth and half-gap of those states (target)
obs,M=phase_masks(tg); X=obs.reshape(-1,64); ro=np.asarray(policy_forward(Worig,X)[5]); rn=np.asarray(policy_forward(WD,X)[5])
for k in ('hold near floor','hold lifted'):
    m=M[k].reshape(-1)&(ro[:,7]>0)&(rn[:,7]<=0); 
    dep=(Z_FLOOR+TOP_RATIO*(X[:,9]-Z_FLOOR)-X[:,51])*100; f=0.5*(X[:,60]-X[:,61])*1000
    ep=np.repeat(np.arange(20),500)
    print(k,'flipped states in target: n',m.sum(),'| depth cm p10 %.2f med %.2f p90 %.2f | half-gap med %.1f | episodes (seed:count):'%(tuple(np.percentile(dep[m],[10,50,90]))+(np.median(f[m]),)) if m.sum() else '',
          {int(tg['seed'][e]):int((m&(ep==e)).sum()) for e in range(20) if (m&(ep==e)).sum()})
# interlock arithmetic check on all recorded observations
_,_,h0d,_,h1d,_=policy_forward(WD,ALLOBS); h0d=np.asarray(h0d); h1d=np.asarray(h1d)
s_dep=ALLOBS[:,51]-(Z_FLOOR+TOP_RATIO*(ALLOBS[:,9]-Z_FLOOR))+0.013; f_all=0.5*(ALLOBS[:,60]-ALLOBS[:,61])
print('max |h0[229]-tanh(250 s)| %.2e | max |h0[75]-tanh(500(f_safe-f))| %.2e | max |h1[190]-tanh(2(u_a+u_b-1))| %.2e'%(
    np.abs(h0d[:,229]-np.tanh(250*s_dep)).max(),np.abs(h0d[:,75]-np.tanh(500*(0.035-f_all))).max(),np.abs(h1d[:,190]-np.tanh(2*(h0d[:,229]+h0d[:,75]-1))).max()))
print('normalised inputs used: max |x| for obs 9, 51, 60, 61:',[float(np.abs((ALLOBS[:,i]-mean[i])/stdv[i]).max().round(2)) for i in (9,51,60,61)],'(clip 10)')
```