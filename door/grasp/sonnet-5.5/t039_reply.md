HYPOTHESIS: the finger runs away at a constant speed (about 0.04 m/s, a viscous drift) once the pull load exceeds what the weakened finger can supply, so the load itself, which is set by how hard the arm pulls in this phase, is the controllable variable. The hold also depends on door yaw (episodes with yaw above 0.95 slip early, low-yaw ones hold much longer), which fits a force balance with a geometry-dependent load.

Reducing the pull push by 10–20% during the loaded phase (lever at its stop, door opening from 0.02 to 0.3) is the "act less strongly" compensation for a weaker finger. To keep it targeted I need the arm-output units that carry the pull in this phase. I'll compute, for each h1 unit, its contribution to the arm action along the mean pull direction in the loaded phase against all other steps, and see whether a selective set exists.

```python
# loaded phase definition on train data
hing=Oall[:,hg]
loaded=(hh>1.45)&(hing>0.02)&(hing<0.30)
endph=(hh>1.4)&(hing>=0.30)
rest=~(loaded|endph)
print("steps loaded/end/rest:",loaded.sum(),endph.sum(),rest.sum())
m_pull=outa[loaded,:7].mean(0); mh=m_pull/np.linalg.norm(m_pull)
print("mean loaded pull vec:",m_pull.round(2)," end-phase mean:",outa[endph,:7].mean(0).round(2))
# contributions per unit along m_hat
Carm=(W2[:7].T@mh)[None,:]*h1a   # [N,256] projection of unit's contribution on mh
PL=Carm[loaded].mean(0); PE=Carm[endph].mean(0); PR=Carm[rest].mean(0)
print("total projection loaded: %.3f (sum units) ; b2 proj %.3f; actual proj %.3f"%(PL.sum(),b2[:7]@mh,outa[loaded,:7].mean(0)@mh))
print("end: %.3f  rest: %.3f"%(PE.sum(),PR.sum()))
sel_ratio=PL/(np.abs(PE)+np.abs(PR)+0.01)
o=np.argsort(-PL)[:25]
print(pd.DataFrame({'unit':o,'PL':PL[o],'PE':PE[o],'PR':PR[o]}).round(3).to_string())
for K in [10,20,40,80]:
    S=np.argsort(-PL)[:K]; print(f"K={K}: loaded {PL[S].sum():.3f}, end {PE[S].sum():.3f}, rest {PR[S].sum():.3f}")
```