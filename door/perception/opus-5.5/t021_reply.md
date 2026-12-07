HYPOTHESIS: The constant +1 cm world-x offset of the target's handle_pos sensor is the main cause of failure: it biases the approach and turning set points and flips the gripper command. With the offset removed in layer 0 (Fix A), only 3 mm zero-mean noise remains, and the target should behave like training.

On target pre-contact states with known truth, Fix A beats the alternatives. Systematic error: A ≈ 0 (eef drift ≤ 0.01 mm/step), blend −0.03 mm/step, B −0.11 mm/step, original +0.32 mm/step. a[7] sign flips: A 2.0%, blend 2.1%, B 6.6%, original 12.3%. B is much worse while turning (training-env rms 0.155, 15% a[7] flips), because its geometry residual is about 13 mm there. The blend gains almost nothing (rms 0.027 vs 0.029) and adds a systematic error, so I drop B and the blend. In the training env, Fix A acts like a −1 cm sensor error (mirror image of the target problem: rms 0.09–0.11, about 10% a[7] flips); that is reported, not required. Next I'll turn Fix A's effect into a success prediction. Using all 100 training and 20 target episodes with known true positions, I'll measure the true x clearance when the eef crosses the stall line (y error ≈ −0.045) and relate it to stalls and success. That gives the clearance margin, the clearance Fix A should restore, and how much margin is left for residual errors (bias misestimate, noise). If stalls only occur below about 0.015 m and training-like clearance is about 0.024, Fix A restores roughly 1 cm of margin.

```python
th_tg = true_h  # target true handle (pre-contact) = matched train
def crossing(o, th):
    te = th - o[:,49:52]
    k = np.where(te[:120,1] > -0.047)[0]
    if len(k)==0: return np.nan, np.nan, -1
    k=k[0]; return te[k,0], te[k,2], k
recs=[]
for i in range(100):
    cx,cz,k=crossing(o_tr[i], th_all[i]); gmax=o_tr[i,:120,60].max(); recs.append(('tr',i,cx,cz,k,int(tr['success'][i]), round(np.abs(o_tr[i,:,13]).max(),2), o_tr[i,k:k+15,60].max() if k>=0 else np.nan))
for i in range(20):
    cx,cz,k=crossing(o_tg[i], th_tg[i]); recs.append(('tg',i,cx,cz,k,int(tg['success'][i]), round(np.abs(o_tg[i,:,13]).max(),2), o_tg[i,k:k+15,60].max() if k>=0 else np.nan))
R=pd.DataFrame(recs,columns=['env','ep','x_cross','z_cross','t_cross','succ','hqmax','grip_after'])
R['stall']=(R.hqmax<0.3)&(R.grip_after<0.01)
bins=[-0.05,0.0,0.01,0.014,0.017,0.02,0.023,0.026,0.04]
R['xbin']=pd.cut(R.x_cross,bins)
print(R.groupby(['xbin','env'],observed=True).agg(n=('succ','size'),succ=('succ','mean'),gripopen=('grip_after',lambda v:(v>0.01).mean())).round(2).to_string())
print('train x_cross quantiles', R[R.env=='tr'].x_cross.quantile([.05,.25,.5,.75,.95]).round(3).values)
print('target x_cross quantiles', R[R.env=='tg'].x_cross.quantile([.05,.25,.5,.75,.95]).round(3).values)
print(R[R.env=='tg'][['ep','x_cross','z_cross','t_cross','succ','grip_after']].round(3).T.to_string())
```