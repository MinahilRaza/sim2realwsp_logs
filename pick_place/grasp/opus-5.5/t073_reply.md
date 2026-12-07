HYPOTHESIS: The target gripper's command ramp is about 2.6-3.1x slower in both directions. In the original policy the slow closing reads as nearly stopped, so the arm's lift latch fires before the fingers reach the carton. Fix A recalibrates the finger-velocity input by this ratio.

Run 71 shows training free-run finger speeds spread from a median of 0.107 to a p75 of about 0.127 m/s width speed. The target is pinned at 0.041 in both directions. So the ratio is 2.6 (to the training median) to 3.1 (to the training plateau), the same for opening and closing. k=3.05 sits at the top of that range.

The higher k carries one risk: amplifying slow post-contact finger creep. In the target that creep is about 0.0038 m/s versus 0.0021 in training, probably because the squeeze force builds more slowly. Under A it would read as about 0.012, which might look like "still closing" during lift and carry. I will measure A's effect on arm actions and a7 by phase in the target and training data for k = 2.63 and 3.05, comparing grasped-before-carry, carry and placed. If either changes lift/carry arm actions substantially for the target successes, I should pick the lower k. If both are small, k=3.05 stays and its justification is the ramp ratio.

```python
def phase_effects(Wset, O, P, name):
    ob=O.reshape(-1,64); a0=acts(Wo,ob); a1=acts(Wset,ob); lab=phase_lab(P).ravel()
    v=np.abs(ob[:,62]-ob[:,63])
    rows=[]
    for L,pn in [(0,'pre-grasp'),(1,'grasped (lift)'),(2,'carry'),(3,'placed')]:
        m=lab==L
        if m.sum()==0: continue
        rows.append((name,pn,int(m.sum()),round(float(np.median(v[m])),4),round(float(np.abs(a1[m,:7]-a0[m,:7]).mean()),3),round(float(np.abs(a1[m,:7]-a0[m,:7]).max()),2),round(float((np.sign(a1[m,7])!=np.sign(a0[m,7])).mean()),3)))
    return rows
W263={'W0':make_qvel_scaled(2.63)[0],'b0':make_qvel_scaled(2.63)[1]}; W263={**Wo,**W263}
R=[]
for k,Wset in [(2.63,W263),(3.05,Wc)]:
    R+=phase_effects(Wset,TGO,TGP,f'tg k={k}')+phase_effects(Wset,TRO,TRP,f'tr k={k}')
print(pd.DataFrame(R,columns=['env','phase','n','median |wvel|','mean|da_arm|','max|da_arm|','a7 sign flips']).to_string())
# target successful episodes only, lift phase: intended eef motion change
succ=np.where(tg['success'])[0]
lab=phase_lab(TGP)
m=np.zeros_like(lab,bool); m[succ]=True; m&=(lab==1)
idx=np.argwhere(m); ob=TGO[idx[:,0],idx[:,1]]
q=ob[:,14:21].astype(np.float64); Jb=jac_batch(q)
for k,Wset in [(2.63,W263),(3.05,Wc)]:
    d0=np.einsum('nij,nj->ni',Jb,0.05*np.clip(acts(Wo,ob)[:,:7],-1,1))*1000; d1=np.einsum('nij,nj->ni',Jb,0.05*np.clip(acts(Wset,ob)[:,:7],-1,1))*1000
    print('target successes, lift phase, k',k,'mean intended eef move orig',np.round(d0.mean(0),1),'edit',np.round(d1.mean(0),1),'mean |diff|',np.round(np.abs(d1-d0).mean(0),1))
```