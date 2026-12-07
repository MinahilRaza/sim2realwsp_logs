HYPOTHESIS: the policy's relay-like feedback on velocities/accelerations of the redundant joints 0/2/4/5/6 becomes a slow large limit cycle in the half-gain target plant, contaminating a[7] (early close votes during descent, open votes during hold) and the wrist pose; the slower joint-1/3 descent velocity (0.71×) is additionally read as the pre-grasp slowdown.

The residual early votes under the edit occur almost only in recorded states where the fingers were already moving or the wrist already rotated as a consequence of the original dither (gripper_qvel/eef_quat/joint_vel swaps flip 25–30% each), i.e. self-reinforcing consequences that should not arise in closed loop once the dither is gone; the one marginal case (ep 4, votes at g2c_z ≈ −0.03 with open fingers) is within the training spread of first-vote heights (sd 1.1 cm). To satisfy the comparison requirement I now evaluate alternative fixes with the same open-loop proxies: (Alt-B) shrinking the limit-cycle amplitude by scaling the redundant joints' outputs (proxied by scaling their perceived v/acc by 0.3), (Alt-C) a negative bias on the gripper output, and (Alt-D) only the v1/v3 rescaling — reporting hold open-vote fractions and descent close-vote profiles in both environments. The chosen edit should dominate: Alt-B/D leave hold open votes, Alt-C trades early votes against hold votes.

```python
Wc=current_weights()
def stats_for(Wd, transform=lambda O:O):
    out={}
    for env,Sd,Sh in [('train',S_tr_d,S_tr_h),('target',S_tg_d,S_tg_h)]:
        ad=policy_act(Wd,transform(Sd)); ah=policy_act(Wd,transform(Sh)); idx=np.digitize(Sd[:,9],bins)
        pf=[round(float((ad[idx==k,7]>0).mean()),2) for k in range(1,len(bins))][2:]
        out[env]=(pf, round(float((ah[:,7]<0).mean()),3), round(float((np.abs(ah[:,[0,2,4,5,6]])>0.9).mean()),2))
    return out
Worig=current_weights(); Worig={k:load_original(k) for k in NAMES}
def altB(O, s=0.3):
    Oc=O.copy(); Oc[:,[31+j for j in (0,2,4,5,6)]]*=s; Oc[:,[38+j for j in (0,2,4,5,6)]]*=s; return Oc
WaltC={k:load_original(k).copy() for k in NAMES}; WaltC['b2'][7]-=0.3
WaltC2={k:load_original(k).copy() for k in NAMES}; WaltC2['b2'][7]-=0.6
def altD(O):
    Oc=O.copy(); Oc[:,[32,34]]*=1.4; return Oc
print('format: descent close-vote frac in g2cz bins [-0.04,-0.03,-0.02,-0.01,0.0] ; hold open-vote frac ; redundant-joint saturation in hold')
for name,Wd,tf in [('original',Worig,lambda O:O),('CHOSEN edit (W0/b0)',Wc,lambda O:O),('Alt-B cycle amp x0.3 (proxy)',Worig,altB),('Alt-C b2[7]-=0.3',WaltC,lambda O:O),('Alt-C2 b2[7]-=0.6',WaltC2,lambda O:O),('Alt-D v1,v3 x1.4 only',Worig,altD)]:
    s=stats_for(Wd,tf); print('%-30s train %s | target %s'%(name,s['train'],s['target']))
```