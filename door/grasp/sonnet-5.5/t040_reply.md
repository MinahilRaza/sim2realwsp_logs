HYPOTHESIS: the gripper acts like a bang-bang (PWM) actuator: each step the finger is driven closed or open with a saturated force according to the sign of a7. The net squeeze on the lever is then proportional to the duty cycle (2p − 1, with p the fraction of steps with a7 > 0), not to my integrated command c. In the early pull p ≈ 0.7, so the squeeze is only about 40% of the maximum, and about 90% in the end phase. A weaker maximum finger force then loses to the pull load exactly in this window, and raising p would raise the squeeze by about 2.5×.

My c-based test could not see this, because c saturates at ±1 after about 7 steps and so hides the duty cycle. I'll test the duty-cycle hypothesis directly: the finger yield against p (fraction of positive a7 around turn completion), controlling for q1_t and environment, in train and target separately.

```python
def duty_feats(O,A,S,eps,env,w0=-5,w1=25):
    rows=[]
    for i in eps:
        t=S[i,1]
        if t<12 or t+45>=500: continue
        a=A[i,t+w0:t+w1,7]
        rows.append(dict(ep=i,env=env,p=(a>0).mean(),a7m=a.mean(),sgn=np.sign(a).mean(),q1_t=O[i,t,60],yld=O[i,t+10:t+40,60].mean()-O[i,t,60],q1eq=O[i,t+20:t+40,60].mean(),q1max=O[i,t:t+40,60].max()))
    return pd.DataFrame(rows)
Dd=pd.concat([duty_feats(O_tr,A_tr,S_tr,range(100),0),duty_feats(O_tg,A_tg,S_tg,range(20),1)],ignore_index=True)
print(Dd.groupby('env')[['p','a7m','sgn','q1eq']].agg(['mean','std']).round(3).T.to_string())
for env in [0,1]:
    D=Dd[Dd.env==env]
    for y in ['yld','q1eq']:
        b,se,r2=ols_fit(D,y,['sgn','q1_t']); print(f"env{env} {y}: b_sgn={b[1]:+.4f}±{se[1]:.4f} (t={b[1]/se[1]:+.1f}) b_q1t={b[2]:+.3f} R2={r2:.2f} | pred at sgn=0.4: {b[0]+b[1]*0.4+b[2]*0.0235:+.4f}, at sgn=1.0: {b[0]+b[1]*1.0+b[2]*0.0235:+.4f}")
b,se,r2=ols_fit(Dd,'q1eq',['sgn','q1_t','env']); print("pooled q1eq: b_sgn=%.4f±%.4f b_env=%.4f±%.4f R2=%.2f"%(b[1],se[1],b[3],se[3],r2))
# binned: target q1eq vs sgn
Dd['sbin']=pd.cut(Dd.sgn,[-1.01,0.0,0.3,0.6,0.8,1.01])
print(Dd.groupby(['env','sbin'],observed=True).agg(n=('ep','size'),q1eq=('q1eq','mean'),q1max=('q1max','mean')).round(4))
```