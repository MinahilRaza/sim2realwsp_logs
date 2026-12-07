HYPOTHESIS: unchanged. I can raise the closing command only after the lever is at its stop by amplifying the "turned-lever" units that are near zero before the turn (not the ones swinging between −1 and +1), so the off-state barely changes.

Amplifying units that swing from −1 to +1 would change the closing command during the turn (more open, by about 0.3), which I want to avoid. The best candidates are units like 194, 10, 244 and 111 whose contribution to a7 is near zero in the earlier bins and turns on at 1.45 rad. I'll select units by a transparent rule (|contribution| < 0.025 in bins 0–4 and a jump of at least 0.03 at the 1.45 transition), derive the scale factor analytically from the required shift, and tabulate the effect on a7 per handle bin for both environments.

```python
off_max=np.abs(cb[0:5]).max(0)
cand=np.where((off_max<0.025)&(jump>0.03))[0]
cand=cand[np.argsort(-jump[cand])]
print("candidate units (off<0.025, jump>0.03):",cand.tolist())
print(pd.DataFrame({'unit':cand,'W2_7':W2[7,cand],'off_max':off_max[cand],'jump':jump[cand],'on_b5':cb[5,cand],'on_b6':cb[6,cand]}).round(3).to_string())
S=cand
on_sum=cb[6,S].sum(); print("sum on-state contrib (bin6):",on_sum.round(3)," off max sum:",np.abs(cb[0:5][:,S]).sum(1).round(3))
target_shift=0.40
alpha=1+target_shift/on_sum; print("alpha for +0.40 shift:",alpha.round(2))
def a7_by_bin(W,O,label):
    xx,_,_,_,_,oo=policy_forward(W,O.reshape(-1,64)); hb=np.abs(O.reshape(-1,64)[:,hq])
    return [oo[(hb>=lo)&(hb<hi),7].mean() for lo,hi in bins_h], [ (oo[(hb>=lo)&(hb<hi),7]>0).mean() for lo,hi in bins_h]
W_new={k:v.copy() for k,v in Wn.items()}; W_new['W2'][7,S]*=alpha
m0,f0=a7_by_bin(Wn,O_tr,'orig'); m1,f1=a7_by_bin(W_new,O_tr,'new')
print("bins:",[f"{lo}-{hi}" for lo,hi in bins_h])
print("train a7 orig",np.round(m0,3)); print("train a7 new ",np.round(m1,3)); print("frac>0 orig",np.round(f0,2)); print("frac>0 new ",np.round(f1,2))
m0t,f0t=a7_by_bin(Wn,O_tg,'orig'); m1t,f1t=a7_by_bin(W_new,O_tg,'new')
print("target a7 orig",np.round(m0t,3)); print("target a7 new ",np.round(m1t,3)); print("frac>0 orig",np.round(f0t,2)); print("frac>0 new ",np.round(f1t,2))
```