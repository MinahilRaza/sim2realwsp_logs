HYPOTHESIS: The target delays each action by 2 control steps (with about 0.7× joint response), so the policy keeps correcting errors its two pending actions are already fixing. It overshoots and rings at 1.5–2.5 Hz in its high-gain (largely lateral) directions, and the ringing both misplaces the fingers and leaks into the gripper output, causing early, high or off-centre grasps.

Run 59 shows the anticipation fix is robust to how it is estimated. Maps computed from pre-grasp-only or hold-only Jacobians differ from the averaged map by at most 0.03. Scaling the pending displacement by ×0.5 or ×1.5 (plant uncertainty) gives graded results: target oscillatory modes 0.918–0.896 (pre) and 0.933–0.899 (hold). Every variant keeps the training loop stable (ρ ≈ 0.94–0.98, no oscillatory mode) and leaves the slow mode unchanged. I also noticed an ordering error: acting on predicted position, a = K_q(q + P·a) + …, gives the map (I − K_q·P)⁻¹, not (I − P·K_q)⁻¹. With P nearly uniform the difference is tiny, but I'll use the correct form. Now I build the candidate weights in memory (not saved), with W2 rows 0–6 and b2[0:7] mapped (row 7, the gripper, untouched). I compare actions on all recorded states of both environments by phase (reach t < 60, approach 60–160, hold > 200). Expected: direction of arm action preserved (cosine ≈ 1), magnitudes reduced most in the linear high-gain region, almost no change where actions are saturated or near zero, and a7 identical. A large direction change in the reach phase would mean the map distorts the learned behaviour beyond a gain change.

```python
Msm2=np.linalg.inv(np.eye(7)-Kq_avg@np.diag(P))
print("corrected map diag",np.round(np.diag(Msm2),3)," max|diff vs earlier|",np.round(np.abs(Msm2-Msm).max(),4))
for ph,K in [('pre',Kpre),('hold',Khold)]:
    print(f"  {ph}: train: {modes_with_map(K,mtr,Msm2)} | target: {modes_with_map(K,mtg,Msm2)}")
W0r=load_original('W2'); b0r=load_original('b2')
Wc=dict(current_weights()); W2c=W0r.copy(); b2c=b0r.copy()
W2c[:7]=Msm2@W0r[:7]; b2c[:7]=Msm2@b0r[:7]
Wc['W2']=W2c; Wc['b2']=b2c
def act_compare(D, idxs, Wnew):
    rows=[]
    for e in idxs:
        o=D['obs'][e]
        p_old=pre_out(W,o); p_new=pre_out(Wnew,o)
        a_old=np.clip(p_old,-1,1); a_new=np.clip(p_new,-1,1)
        for nm,sl in [('reach',slice(0,60)),('approach',slice(60,160)),('hold',slice(200,500))]:
            ao=a_old[sl,:7]; an=a_new[sl,:7]
            cos=(ao*an).sum(1)/(np.linalg.norm(ao,axis=1)*np.linalg.norm(an,axis=1)+1e-9)
            rows.append(dict(phase=nm,cos=cos.mean(),norm_ratio=np.linalg.norm(an,axis=1).mean()/np.linalg.norm(ao,axis=1).mean(),
                             sat_old=(np.abs(ao)>0.99).mean(),sat_new=(np.abs(an)>0.99).mean(),
                             d_a7=np.abs(a_new[sl,7]-a_old[sl,7]).max()))
    return pd.DataFrame(rows).groupby('phase').mean().round(3)
print("TARGET"); print(act_compare(tg,range(20),Wc).to_string())
print("TRAIN");  print(act_compare(tr,range(100),Wc).to_string())
```