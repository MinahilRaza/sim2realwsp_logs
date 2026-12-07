HYPOTHESIS: The target cube is larger and much heavier. Its unanticipated weight makes the policy's proportional height feedback sag ~0.9 cm during the carry, so the cube ends near or below the 0.84 m threshold. Approach collisions are a pre-existing weakness (10% of training episodes), only mildly amplified by the bigger cube.

Open-gripper collisions with the cube top happen in training too: 10/100 episodes, including target-collision episodes 6, 16 and 18, at dz ≈ −0.027 to −0.029 with a ~1.5 cm lateral offset. In the target they occur 4 mm higher because the cube top is higher, and in 4/20 episodes. So the approach weakness is mostly inherited, not target-specific. The target-specific failure mode is the low carry height (failures 10 and 15, marginal 1 and 3). I will therefore build the main fix as anticipatory weight compensation added through the network's own "carrying the cube" representation. Next I will characterise the h1 (and h0) units by phase, on training and target data: approach with the gripper open; closed on the cube on the table; carrying (cube ≥ 1 cm above rest, in hand); and closed on nothing (missed grasp). I am looking for units that switch cleanly between carry and non-carry states in both environments. Units that are near-saturated in carry and stable elsewhere would make a clean gate. If carry information is spread thinly, I'll need several units.

```python
def phases(D,nE):
    P=np.full((nE,500),-1)
    for e in range(nE):
        o=D['obs'][e]; sep=o[:,56]-o[:,57]; d=np.linalg.norm(o[:,7:10],axis=1)
        rest=o[60,2]
        appr=(sep>0.075)&(o[:,2]<rest+0.002)&(np.arange(500)>=20)
        table=(sep<0.072)&(o[:,2]<rest+0.003)&(d<0.03)
        carry=(o[:,2]>rest+0.01)&(d<0.03)
        empty=(sep<0.01)&(d>0.04)   # closed on nothing, away from cube
        P[e,appr]=0; P[e,table]=1; P[e,carry]=2; P[e,empty]=3
    return P
Pt=phases(tr,100); Pg=phases(tg,20)
_,_,H0t,_,H1t,_=policy_forward(W, tr['obs'].reshape(-1,60)); _,_,H0g,_,H1g,_=policy_forward(W, tg['obs'].reshape(-1,60))
H1t=np.asarray(H1t); H1g=np.asarray(H1g); H0t=np.asarray(H0t); H0g=np.asarray(H0g)
pt=Pt.reshape(-1); pg=Pg.reshape(-1)
print('counts train',[ (pt==k).sum() for k in range(4)],'target',[(pg==k).sum() for k in range(4)])
def phase_stats(H,p):
    return np.stack([H[p==k].mean(0) for k in range(4)]), np.stack([H[p==k].std(0) for k in range(4)])
Mu_t,Sd_t=phase_stats(H1t,pt); Mu_g,Sd_g=phase_stats(H1g,pg)
# separation carry vs approach & table
sep_score=(Mu_t[2]-np.maximum.reduce([Mu_t[0],Mu_t[1]]))/(Sd_t[2]+np.maximum(Sd_t[0],Sd_t[1])+1e-3)
sep_neg=(np.minimum.reduce([Mu_t[0],Mu_t[1]])-Mu_t[2])/(Sd_t[2]+np.maximum(Sd_t[0],Sd_t[1])+1e-3)
best=np.argsort(-np.maximum(sep_score,sep_neg))[:15]
tab=pd.DataFrame({'unit':best,'score':np.maximum(sep_score,sep_neg)[best],
 'appr_t':Mu_t[0,best],'table_t':Mu_t[1,best],'carry_t':Mu_t[2,best],'empty_t':Mu_t[3,best],'sd_carry_t':Sd_t[2,best],
 'appr_g':Mu_g[0,best],'table_g':Mu_g[1,best],'carry_g':Mu_g[2,best],'empty_g':Mu_g[3,best],'sd_carry_g':Sd_g[2,best]})
print(tab.round(3).to_string())
```