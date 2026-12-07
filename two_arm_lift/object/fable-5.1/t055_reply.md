HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's descent is an open-loop feed-forward motion that does not wait for horizontal alignment (it starts descending from the home pose at ~2 mm/step while the horizontal servo is still slow), so in the target the fingertips reach the loop height while still 4–9 cm inboard of the bar and the arm stalls.

Scaling the horizontal relative-vector inputs (k=2–3) only moves the intended up/out ratio from −1.04 to −0.66 and also increases the descent, so it cannot halve the path slope; and the policy field shows the vertical command simply does not depend on horizontal alignment. The missing dependence must be added: "hold height (counteract the feed-forward descent) while the handle is still more than ~1.5–2 cm inboard-ward of the gripper, descend when aligned", which switches itself off during grasp/lift/hold because rel_out≈0 there. I will implement it through two repurposed hidden units per arm (a layer-0 threshold unit on the relative vector's inboard component, relayed by a layer-1 unit to a joint-space direction that produces +z eef motion); this is a gated-controller edit, which I will state as such. First I check (a) which units are least used (tiny outgoing weights / near-constant activations) so repurposing costs nothing, and (b) that the world-frame y-component of the relative vector is a usable proxy for the handle-frame "out" distance across the pot yaw range in both datasets.

```python
# (a) free-unit candidates
Oall=np.concatenate([o_tr.reshape(-1,119), o_tg.reshape(-1,119)])
x,pre0,h0,pre1,h1,out=policy_forward(W,Oall)
infl0 = np.linalg.norm(W['W1'],axis=0)*h0.std(0)   # layer-0 unit influence on layer 1
infl1 = np.linalg.norm(W['W2'],axis=0)*h1.std(0)   # layer-1 unit influence on output
i0=np.argsort(infl0)[:8]; i1=np.argsort(infl1)[:8]
print('least influential layer-0 units:', [(int(u), round(float(infl0[u]),3), round(float(h0[:,u].mean()),2), round(float(h0[:,u].std()),3)) for u in i0])
print('least influential layer-1 units:', [(int(u), round(float(infl1[u]),3), round(float(h1[:,u].mean()),2), round(float(h1[:,u].std()),3), round(float(np.linalg.norm(W['W2'][:,u])),3)) for u in i1])
# (b) rel y-component vs handle-frame out distance (approach states, both envs)
for name,o in [('train',o_tr),('target',o_tg)]:
    Os=o[:,0:40].reshape(-1,119)
    for which in [0,1]:
        rel=Os[:,13:16] if which==0 else Os[:,16:19]
        relf=frame_motion(Os, rel, which)   # (out, side, up)
        ycomp = -rel[:,1] if which==0 else rel[:,1]
        print(f'{name} arm{which}: corr(out, ycomp)={np.corrcoef(relf[:,0],ycomp)[0,1]:.3f}; mean ratio ycomp/out {np.mean(ycomp[relf[:,0]>0.02]/relf[relf[:,0]>0.02,0]):.2f} (min {np.min(ycomp[relf[:,0]>0.02]/relf[relf[:,0]>0.02,0]):.2f}); |x-comp| mean {np.abs(rel[:,0]).mean()*100:.1f} cm')
# pot yaw distribution
q=o_tr[:,0,3:7]; yaw=2*np.arctan2(q[:,2],q[:,3]); print('train yaw deg: min %.0f max %.0f'%(np.degrees(yaw).min(),np.degrees(yaw).max()))
print('handle0 dir at yaw 0? sample: seed with smallest |yaw|', np.degrees(yaw[np.argmin(np.abs(np.degrees(yaw)-np.round(np.degrees(yaw)/180)*180))]))
```