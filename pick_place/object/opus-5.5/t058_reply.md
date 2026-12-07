HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's approach is tuned to the training carton's top: its close decision is driven mainly by arm-deceleration and finger-feedback cues with only weak use of relative height. The fingers therefore commit about 3.6 cm too high in many episodes and close on air or on the top edge. Episodes succeed when the command dithers long enough for the hand to descend further.

The finger traces show a sign-integrated actuator target followed with lag. Committed closing ramps to about 3.5 mm/step, so from onset to carton width takes only about 4 steps, and dithering keeps the fingers near 31–38 mm. Target seed 0 shows the policy can self-correct (it closed to 22.9 mm on air, reopened and re-closed lower). Whether an edit makes the hand grasp lower is a closed-loop question, so I will build the finger part of a free-space surrogate from data. The finger target integrates −k·sign(a) per step, clipped to [0, 0.04]. The finger follows it with linear second-order dynamics, fitted by least squares for each candidate k. I will choose the k with the lowest next-step error. A finger model with RMSE well under 0.5 mm, together with the near-exact arm model, makes closed-loop approach rollouts usable for comparing fixes.

```python
def finger_target_hist(acts7, k, y0=0.04):
    y=np.empty(len(acts7)+1); y[0]=y0
    for t,a in enumerate(acts7): y[t+1]=np.clip(y[t]-k*np.sign(a),0,0.04)
    return y
best=None
for k in [0.002,0.003,0.004,0.005,0.006,0.008]:
    rows=[];tgt1=[];tgtv=[]
    for i in range(100):
        g=tr['phase_first_step'][i,1]; g=g if g>0 else 150
        y=finger_target_hist(Oa[i,:,7],k)
        for t in range(2,min(g-1,150)):
            fq,fv=Oo[i,t,60],Oo[i,t,62]
            rows.append([fv,y[t+1]-fq]); tgt1.append(Oo[i,t+1,60]-fq); tgtv.append(Oo[i,t+1,62])
    X=np.array(rows);T1=np.array(tgt1);TV=np.array(tgtv)
    cp,_,_,_=np.linalg.lstsq(X,T1,rcond=None); cvv,_,_,_=np.linalg.lstsq(X,TV,rcond=None)
    ep=np.sqrt(((T1-X@cp)**2).mean())*1000; ev=1-((TV-X@cvv)**2).sum()/((TV-TV.mean())**2).sum()
    print(f'k {k}: fq coef {cp.round(4)} rmse {ep:.3f} mm | fqv coef {cvv.round(3)} R2 {ev:.3f}')
    if best is None or ep<best[0]: best=(ep,k,cp,cvv)
FK_K,FCP,FCV=best[1],best[2],best[3]; print('chosen k',FK_K)
# eef_quat_site vs eef_quat relation
print('eef_quat vs eef_quat_site max diff', np.abs(Oo[:,:,52:56]-Oo[:,:,56:60]).max())
```