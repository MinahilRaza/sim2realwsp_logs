HYPOTHESIS: The main cause of target failure is the target controller's ±0.15 per-component base velocity cap, which distorts the direction and curvature of the policy's walking and halves its speed. The real Spot's slower lateral response adds to it; the policy's strong self-latching through the unclipped last_action input may make the resulting overshoots persist.

Fix B's effect on top of A is small and uniform across phases (mean |Δa| ≤ 0.03 everywhere, max ≈ 0.3 on one arm output). So it is a safe consistency addition that does not single out any phase or episode. Before finalising, I want to understand how much of the over-rotation is driven by the policy's latching, since last_action is by far its most influential input. In target 15, between t ≈ 29 s and 36 s, the policy kept commanding the same lateral push (raw vy ≈ -5 to -8) while e went from +19° to -25°. On those recorded steps I will recompute the actions with the velocity part of last_action replaced by neutral values (zero, and the dataset mean). If the de-latched policy would have reversed or stopped near e ≈ 0, the overshoot is a latching effect that slower dynamics amplify, and gain changes on the latching path become a candidate. If it still pushes, the geometry inputs drive the push and latching is not the issue.

```python
k=15; o=tg['obs'][k,:int(tg['length'][k])]; e=np.rad2deg(np.arctan2(o[:,44],o[:,45]))
tt=P[k]['t'].values-P[k]['t'].values[0]
idx=np.where((tt>28.5)&(tt<36))[0][::15]
X=o[idx]
a0=fwd(W_orig,X)
X1=X.copy(); X1[:,34:37]=0; a1=fwd(W_orig,X1)
X2=X.copy(); X2[:,34:42]=Otr[:,34:42].mean(0); a2=fwd(W_orig,X2)
X3=X.copy(); X3[:,34:42]=0; a3=fwd(W_orig,X3)
df=pd.DataFrame({'t':tt[idx].round(1),'e':e[idx].round(1),'gx':o[idx,31].round(2),'gy':o[idx,32].round(2),
   'orig_v':[np.round(a[:3],1).tolist() for a in a0],'velLA=0':[np.round(a[:3],1).tolist() for a in a1],'allLA=mean':[np.round(a[:3],1).tolist() for a in a2],'allLA=0':[np.round(a[:3],1).tolist() for a in a3],
   'orig_arm':[np.round(np.clip(a[3:],-1,1),1).tolist() for a in a0],'allLA=0 arm':[np.round(np.clip(a[3:],-1,1),1).tolist() for a in a3]})
print(df.to_string())
```