HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach ("push outward and down until the bar blocks the hand, then close") lands the fingertips on the loop/rim while still inboard, and its continued downward push creates friction that stops the outward slide, so the hand never reaches the bar.

The dynamics are consistent (actual ≈ 0.13–0.15 × intended for both axes) and the gripper-close decision is driven by rel_up (closes once the grip site is within ~1 cm of the bar), so slowing the final descent does not break the close logic. I now design the clearance gate's output direction: the joint-space action Δa = J⁺·(0,0,1)/0.05 at the approach/stall configurations of each arm, check how consistent it is across states (the leakage into horizontal motion when a single fixed Δa is used), and compute the net intended (out, up) motion in the recorded stall states for several gate strengths v, to pick a v that makes the fingertip contact slide (net down small relative to the outward push) while still allowing a slow descent when the fingers straddle the bar.

```python
# representative configurations: target approach+stall states t=5..60 (both arms), pre-grasp
cfg0=[];cfg1=[]
for i in range(20):
    for t in range(5,61):
        cfg0.append(o_tg[i,t,19:26]); cfg1.append(o_tg[i,t,69:76])
cfg0=np.array(cfg0); cfg1=np.array(cfg1)
def pinv_dir(q,base,yaw):
    J=jac(q,base,yaw); return J.T@np.linalg.solve(J@J.T+1e-6*np.eye(3), np.array([0,0,1.]))
d0=np.array([pinv_dir(q,B0,np.pi/2) for q in cfg0[::7]]); d1=np.array([pinv_dir(q,B1,-np.pi/2) for q in cfg1[::7]])
D0=d0.mean(0); D1=d1.mean(0)
print('J+ z-direction arm0 mean', D0.round(3),' std', d0.std(0).round(3))
print('J+ z-direction arm1 mean', D1.round(3),' std', d1.std(0).round(3))
# leakage: J@D at each config
L0=np.array([jac(q,B0,np.pi/2)@D0 for q in cfg0[::7]]); L1=np.array([jac(q,B1,-np.pi/2)@D1 for q in cfg1[::7]])
print('arm0: J@D0 -> z comp mean %.3f (min %.3f), horizontal |.| mean %.3f max %.3f'%(L0[:,2].mean(),L0[:,2].min(),np.linalg.norm(L0[:,:2],axis=1).mean(),np.linalg.norm(L0[:,:2],axis=1).max()))
print('arm1: J@D1 -> z comp mean %.3f (min %.3f), horizontal |.| mean %.3f max %.3f'%(L1[:,2].mean(),L1[:,2].min(),np.linalg.norm(L1[:,:2],axis=1).mean(),np.linalg.norm(L1[:,:2],axis=1).max()))
# also check on training grasp/hold configurations (where gate may be on during lift start)
cfgh0=o_tr[:,60:120:10,19:26].reshape(-1,7); cfgh1=o_tr[:,60:120:10,69:76].reshape(-1,7)
Lh0=np.array([jac(q,B0,np.pi/2)@D0 for q in cfgh0[::5]]); Lh1=np.array([jac(q,B1,-np.pi/2)@D1 for q in cfgh1[::5]])
print('train t60-120 configs: arm0 z %.3f horiz %.3f ; arm1 z %.3f horiz %.3f'%(Lh0[:,2].mean(),np.linalg.norm(Lh0[:,:2],axis=1).mean(),Lh1[:,2].mean(),np.linalg.norm(Lh1[:,:2],axis=1).mean()))
# stall states: net intended motion after adding v*D/0.05 to the arm action (pre-clip)
stall=[]
for i in range(20):
    for which,col,eefc in [(0,2,54),(1,3,104)]:
        g=tg['phase_first_step'][i,col]; tmax=g if g>0 else 500
        for t in range(20,min(tmax,200),3):
            vmag=np.linalg.norm(o_tg[i,t+1,eefc:eefc+3]-o_tg[i,t,eefc:eefc+3]); r=relw(o_tg,i,t,which)
            if vmag<0.0005 and np.linalg.norm(r)<0.12 and r[2]>-0.035: stall.append((i,t,which))
print('n stall states (gate would be on):',len(stall))
x_,_,_,_,h1s,outs=policy_forward(W,np.array([o_tg[i,t] for i,t,_ in stall]))
for v in [0,8,12,16,20]:
    res=[]
    for n,(i,t,which) in enumerate(stall):
        pre=outs[n].copy(); sl=slice(0,7) if which==0 else slice(8,15); D=D0 if which==0 else D1
        pre[sl]+=v/1000.0*D/0.05; a=np.clip(pre,-1,1)
        q=o_tg[i,t,19:26] if which==0 else o_tg[i,t,69:76]; J=jac(q,B0 if which==0 else B1, np.pi/2 if which==0 else -np.pi/2)
        m=to_frame(o_tg,i,t,which,J@(0.05*a[sl])); res.append(m)
    res=np.array(res)*1000
    slide=np.mean(res[:,0] > np.maximum(-res[:,2],0))
    print(f'v={v:2d}: net intended out {res[:,0].mean():+6.1f} (min {res[:,0].min():+6.1f}), up {res[:,2].mean():+6.1f} (10/50/90 pct {np.percentile(res[:,2],[10,50,90]).round(1)}); frac out>|down| {slide:.2f}')
```