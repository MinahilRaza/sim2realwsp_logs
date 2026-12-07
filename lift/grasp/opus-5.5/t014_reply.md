HYPOTHESIS: The target cube is heavier. Held cubes slide down in the fingers and the arm sags, so successful target holds end only millimetres above the 0.84 m threshold, and marginal grasps (off-centre or high) fail outright. The policy's lift height/effort is calibrated for the lighter cube.

Ep 6 target is not a strength failure. The gripper closed early with the grip site 1.2 cm above the cube centre, lifted to 0.843 m, then the policy itself commanded joint 1 forward (+0.5) and settled at a cube height of 0.824 m. Ep 18 shows the policy recovering late with a clean regrasp and a fast lift. The early divergence that leads to these different grasps is chaotic amplification of solver-level differences (~1e-5) that starts long before contact, so individual failures are partly luck. The systematic effect of the change is what the fix should target. A key hint is in run 4: target final cube heights (ep 1: 0.843, ep 2: 0.844) sit right at the threshold, while training ends at ~0.855. I will now quantify, for all successful holds in both environments, how cube height evolves after lifting (peak, slip rate, final margin above 0.84 m). If the target margin is systematically small and shrinking over time, many unseen episodes will fail at the last step, and the main fix is to restore a holding height with margin.

```python
def margin_stats(O, S, eps):
    out=[]
    for i in eps:
        cz=O[i,:,2]; up=np.where(cz>0.84)[0]
        if len(up)==0: out.append(None); continue
        t0=up[0]
        seg=cz[t0+30:] if t0+30<500 else cz[t0:]
        ez=O[i,t0+30:,47]; off=ez-seg
        # slope of cz over last 300 steps
        tt=np.arange(200,500); sl=np.polyfit(tt,cz[200:],1)[0]*300
        sl_off=np.polyfit(tt,(O[i,200:,47]-cz[200:]),1)[0]*300
        out.append((cz[t0:].max(), cz[-1], cz[200:].min(), sl, sl_off, O[i,200:,47].mean()))
    return out
mt = margin_stats(Otr,None,range(100)); mg = margin_stats(Otg,None,range(20))
def agg(m, succ):
    a=np.array([x for x,s in zip(m,succ) if x is not None and s])
    return a
at=agg(mt,tr['success']); ag=agg(mg,tg['success'])
names=['peak cz','final cz','min cz t>=200','dcz over last300','d(ez-cz) last300','mean ez t>=200']
for k,n in enumerate(names):
    print(f"{n:20s} train(succ,n={len(at)}) mean {at[:,k].mean():.4f} sd {at[:,k].std():.4f} min {at[:,k].min():.4f} | target(succ,n={len(ag)}) mean {ag[:,k].mean():.4f} sd {ag[:,k].std():.4f} min {ag[:,k].min():.4f}")
print('target final cz sorted', np.sort(Otg[:,-1,2]).round(4))
print('train final cz (first 20) sorted', np.sort(Otr[:20,-1,2]).round(4))
print('train final cz 100: fraction in (0.84,0.85)', ((Otr[:,-1,2]>0.84)&(Otr[:,-1,2]<0.85)).mean(), ' target', ((Otg[:,-1,2]>0.84)&(Otg[:,-1,2]<0.85)).mean())
```