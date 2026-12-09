HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag; the remaining static error is the policy's aiming bias with the body frozen, and too much error gain can send the arm to wrong places.

The far-goal check exposes a risk. Under error gain 1.5 the mean error vector is far from the median (y -7 to -9 cm against +1-2 cm), so some goals end up grossly wrong, while gain 1.3 shows no such outliers. Far goals also stay short and high even with the aim shift: radial error 2.7-4.3 cm, growing with reach. I will count gross failures (over 15 cm) for each candidate and gain across the far, random and library sets, to pin down where they begin.

```python
def gross(W, goals, ini_rows):
    ini=make_init(init_tr, goals, ini_rows)
    o=simulate_tr(W, init=ini, idx=np.arange(len(goals)), noise=0.0); w=slice(350,400)
    d=o['D'][w].mean(0); return int((d>0.15).sum()), int(score_tr(o).sum()), np.where(d>0.15)[0]
sets={'far100':(Gf,rf),'new200':(Gn,start),'new150':(Gm,np.random.default_rng(5).integers(0,100,150))}
cand={'orig':W0orig,'D':Dw}
for g in [1.15,1.2,1.3,1.4,1.5]:
    cand[f'D+err{g}']=edit_err(g,Dw)
cand['K3 (1.3,vg)']=K3
cand['(1.2,vg)']=edit_vgoal(edit_err(1.2,Dw),(0,0,-0.015))
cand['(1.0,vg)']=edit_vgoal(Dw,(0,0,-0.015))
cand['K5 (1.5,vg)']=K5
for k,W in cand.items():
    line=f"{k:14s}"
    for name,(G,rows) in sets.items():
        gr,sc,ix=gross(W,G,rows); line+=f" | {name}: gross {gr:2d} succ {sc:3d}/{len(G)}"
    o1=simulate_tr(W, noise=0.0); d1=o1['D'][350:400].mean(0); line+=f" | lib gross {(d1>0.15).sum()} succ {score_tr(o1).sum()}"
    print(line)
```