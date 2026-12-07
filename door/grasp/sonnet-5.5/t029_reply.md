HYPOTHESIS: the finger squeeze during the pull is limited by the gripper command, not only by the actuator. The command integrates sign(a7) at about 0.15 per step (best fit, correlation −0.96). Around turn completion and the early pull, the implied command is only c ≈ 0.6–0.8 in both environments, so the finger target is not fully closed and the grip force is well below its maximum. With a weaker actuator (and the load arriving right away) the finger yields to its limit. Commanding a7 firmly positive from the moment the lever is turned would raise the pinch force by roughly 1.3–1.5× at the same deflection, which would more than offset a 10–20% weaker actuator.

To implement this from the network's own computation, I'll look for the hidden units that carry a7 in the turned phase and are selective for it. I'll quantify, per h1 unit, its mean contribution to a7 in the turned phase against other phases, and see how much of the turned-phase closing already comes from a small set of such units.

```python
# all training obs (100x500) + phase masks
Oall=O_tr.reshape(-1,64); Aall=A_tr.reshape(-1,8)
Wn={n:load_original(n) for n in NAMES}
xa,p0a,h0a,p1a,h1a,outa=policy_forward(Wn,Oall)
hh=np.abs(Oall[:,hq]); 
turned=hh>1.4; early=(hh>1.0)&(hh<=1.4); other=hh<=1.0
print("fraction steps turned/early/other:",turned.mean().round(3),early.mean().round(3),other.mean().round(3))
print("a7 pre-clip mean turned/early/other:",outa[turned,7].mean().round(3),outa[early,7].mean().round(3),outa[other,7].mean().round(3))
c7=W2[7][None,:]*h1a   # contributions [N,256]
mt=c7[turned].mean(0); mo=c7[other].mean(0); me=c7[early].mean(0)
sel=mt-mo
order=np.argsort(-sel)[:15]
print("b2[7]=",b2[7].round(3)," total a7 turned = b2 + sum(contribs) =",(b2[7]+mt.sum()).round(3)," other:",(b2[7]+mo.sum()).round(3))
print("top-15 units by turned-minus-other contribution to a7:")
print(pd.DataFrame({'unit':order,'W2_7':W2[7,order],'h1_turned':h1a[turned][:,order].mean(0),'h1_other':h1a[other][:,order].mean(0),'c_turned':mt[order],'c_other':mo[order],'c_early':me[order]}).round(3).to_string())
for K in [5,10,20,40]:
    S=order[:K]; print(f"K={K}: sum contrib turned {mt[S].sum():.3f}, other {mo[S].sum():.3f}, early {me[S].sum():.3f}")
# how pure are they? check negative-selective units
order_neg=np.argsort(sel)[:5]; print("most negative sel units",order_neg.tolist(),sel[order_neg].round(3).tolist())
```