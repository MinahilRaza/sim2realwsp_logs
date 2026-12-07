HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

The truth table confirms each condition switches the gate as designed (band −3.8…−1 cm, |ż| < 0.6 mm/step, pot z < 0.92). Now I check that (i) the collateral cost of the 11 repurposed units leaves the baseline behaviour intact: the change of intended eef motion (mm/step) and of the gripper commands on training states by phase, compared with the policy's own step-to-step variability; and (ii) the float dynamics are self-consistent: on recorded stall states I construct the state a few mm after lift-off (joints shifted via J⁺ for +3 mm, vertical velocity +1 mm/step) and verify the gate switches off and the policy itself then commands down-and-outward again (so the hand hovers at the contact height while being pushed outward), and with the hand lifted but stationary the gate is on again.

```python
Ws=current_weights()
_,_,_,_,_,out_n=policy_forward(Ws,Otr); a_n=np.clip(out_n,-1,1)
# intended motion change by phase (subsample for speed)
sub=np.arange(0,len(Otr),25)
def motion_change(mask):
    idx=sub[mask[sub]]
    d0_=[];d1_=[]
    for n in idx:
        e,t=divmod(n,500)
        J=jac(Otr[n,19:26],B0,np.pi/2); d0_.append(J@(0.05*(a_n[n,0:7]-a_o[n,0:7])))
        J=jac(Otr[n,69:76],B1,-np.pi/2); d1_.append(J@(0.05*(a_n[n,8:15]-a_o[n,8:15])))
    d0_=np.array(d0_)*1000; d1_=np.array(d1_)*1000
    return np.linalg.norm(d0_,axis=1).mean(), d0_.mean(0), np.linalg.norm(d1_,axis=1).mean(), d1_.mean(0), len(idx)
for nm,mask in [('approach',appr),('grasping',grasping),('holding',holding)]:
    m0_,b0_,m1_,b1_,n_=motion_change(mask)
    print(f'{nm:9s} (n={n_}): |d intended motion| arm0 {m0_:.2f} mm/step (mean vec {b0_.round(2)}), arm1 {m1_:.2f} (mean {b1_.round(2)}); gripper cmd |da| arm0 {np.abs(a_n[mask,7]-a_o[mask,7]).mean():.3f} arm1 {np.abs(a_n[mask,15]-a_o[mask,15]).mean():.3f}')
# natural step-to-step variability of intended motion in holding for reference
idx=sub[holding[sub]][:300]; var=[]
for n in idx:
    if n+1<len(Otr) and holding[n+1]:
        J=jac(Otr[n,19:26],B0,np.pi/2); var.append(np.linalg.norm(J@(0.05*(a_o[n+1,0:7]-a_o[n,0:7]))))
print('reference: natural step-to-step |d intended motion| arm0 in hold: %.2f mm/step'%(1000*np.mean(var)))
# (ii) lifted-off counterfactual on stall states (arm with gate on)
cnt=0; res_lift=[]; res_still=[]
for n,(i,t,which) in enumerate(stall):
    if not onm[n]: continue
    ob=o_tg[i,t].copy(); qs,vs,es,rs,base,yaw=(19,40,54,13,B0,np.pi/2) if which==0 else (69,90,104,16,B1,-np.pi/2)
    q=ob[qs:qs+7]; J=jac(q,base,yaw); dq=J.T@np.linalg.solve(J@J.T+1e-6*np.eye(3),np.array([0,0,0.003]))
    ob[qs:qs+7]=q+dq; ob[qs+7:qs+14]=np.cos(q+dq); ob[qs+14:qs+21]=np.sin(q+dq); ob[es+2]+=0.003; ob[rs+2]-=0.003
    ob_still=ob.copy(); ob[vs:vs+7]=dq/np.linalg.norm(dq)*0.001/0.05/ (J[2]@(dq/np.linalg.norm(dq)))  # velocity giving +1mm/step zdot
    _,_,_,_,h1l,outl=policy_forward(Ws,ob[None]); _,_,_,_,h1s,outs_=policy_forward(Ws,ob_still[None])
    g=G0 if which==0 else G1; sl=slice(0,7) if which==0 else slice(8,15)
    al=np.clip(outl[0],-1,1); ast=np.clip(outs_[0],-1,1)
    res_lift.append((h1l[0,g], *to_frame(o_tg,i,t,which,J@(0.05*al[sl]))*1000)); res_still.append((h1s[0,g], *to_frame(o_tg,i,t,which,J@(0.05*ast[sl]))*1000))
    cnt+=1
res_lift=np.array(res_lift); res_still=np.array(res_still)
print('lifted 3mm & rising 1mm/step: gate on frac %.2f; policy net (out,side,up) mean %s'%((res_lift[:,0]>0).mean(), res_lift[:,1:].mean(0).round(1)))
print('lifted 3mm & stationary:      gate on frac %.2f; net (out,side,up) mean %s'%((res_still[:,0]>0).mean(), res_still[:,1:].mean(0).round(1)))
```