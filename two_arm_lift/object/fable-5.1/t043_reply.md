HYPOTHESIS: The target pot body is scaled ~1.2× (16.8 cm instead of 14 cm) with the original handles attached, so each handle sits 2.8 cm higher and 1.4 cm farther from the pot centre than in training; the policy infers handle location from absolute cues (pot_pos/quat, fixed home-pose timing) rather than from the relative gripper-to-handle vector, so the arms stop near the old handle location and miss the handle.

The geometry is now clear and consistent: pot centre 8.4 cm above the table (vs 7.0), handles 15.8 cm up (vs 13.0) and 16.9 cm out (vs 15.5): body ×1.2, handle loop unchanged (8.5 cm beyond the wall in both). Initial states are identical for matched seeds, so all differences come from the pot. The failing target episodes have minimum eef–handle distances of 3–7 cm instead of 2–3 cm, so the reach is where it breaks. I now measure where the gripper ends up relative to the handle (in a pot-aligned frame: outward / sideways / up) at the moment of closest approach, for both environments; if the residual in target episodes is systematically "handle is +1.4 cm outward and +2.8 cm above the gripper", the policy is aiming at the training handle location, confirming it ignores the relative vector. I also check which inputs the network is sensitive to by a counterfactual: feeding target observations with handle/relative inputs replaced by their training-geometry values and measuring how much the action changes.

```python
def frame_res(o, eps, t_idx, which):
    out=[]
    for e,t in zip(eps,t_idx):
        pot=o[e,t,0:3]; h = o[e,t,7:10] if which==0 else o[e,t,10:13]
        rel = o[e,t,13:16] if which==0 else o[e,t,16:19]   # handle - eef
        outv = h-pot; outv[2]=0; outv/=np.linalg.norm(outv)
        side = np.array([-outv[1],outv[0],0])
        out.append([rel@outv, rel@side, rel[2]])
    return np.array(out)
for name,o,d0,d1 in [('train',o_tr,d0tr,d1tr),('target',o_tg,d0tg,d1tg)]:
    eps=np.arange(o.shape[0])
    for which,d in [(0,d0),(1,d1)]:
        # time of first reaching below 6cm or min
        tmin=d.argmin(1)
        r=frame_res(o,eps,tmin,which)
        print(name,'arm',which,'residual (handle-eef) at closest approach, mm: out/side/up  mean',(1000*r.mean(0)).round(1),' median',(1000*np.median(r,0)).round(1))
        if name=='target': print('   per-episode:',(1000*r).round(0).astype(int).tolist())
# sensitivity: actions on target obs vs obs with handle inputs replaced by training-geometry values
W = current_weights()
def train_geom_obs(o):
    o2=o.copy()
    for e in range(o.shape[0]):
        pot=o[e,:,0:3]
        for which,(hs,rs) in enumerate([(slice(7,10),slice(13,16)),(slice(10,13),slice(16,19))]):
            h=o[e,:,hs]; outv=h-pot; outv[:,2]=0; outv/=np.linalg.norm(outv,axis=1,keepdims=True)
            h_new = pot + 0.155*outv + np.array([0,0,0.06]) - np.array([0,0,0.014])  # training pot at same bottom height: centre 1.4cm lower
            o2[e,:,hs]=h_new; o2[e,:,rs]=o[e,:,rs]+(h_new-h)
        o2[e,:,2]=o[e,:,2]-0.014
    return o2
o_tg_mod = train_geom_obs(o_tg)
T=60
a_orig = policy_act(W,o_tg[:,:T].reshape(-1,119)).reshape(20,T,16)
a_mod = policy_act(W,o_tg_mod[:,:T].reshape(-1,119)).reshape(20,T,16)
print('mean |da| per action dim (first 60 steps) when handle inputs set to training geometry:',np.abs(a_orig-a_mod).mean((0,1)).round(3))
```