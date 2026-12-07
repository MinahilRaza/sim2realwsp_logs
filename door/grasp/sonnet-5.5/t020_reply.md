HYPOTHESIS: the hand outruns the lever during the early pull (about 1.1 cm more eef y-travel than in training, while the handle itself moves identically). The finger-1 pad then yields because the gripper command (the integral of sign(a7)) has not saturated at fully closed, so the finger holds with little force. In the target the weaker closing leaves less margin.

The world-frame data supports this. The handle and door move identically in both environments (handle y +0.0727 against +0.0722 over 40 steps), but the eef travels about 1.1 cm further in y in the target, with similar arm commands. So the hand slides relative to the lever, and the grip, not the door, is what differs. I'll test the gripper-command mechanism directly. I'll reconstruct the gripper integrator c_t = clip(c_(t−1) + 0.2·sign(a7_t), −1, 1) as a model of the data, and check whether the integrator state in the early-pull window predicts finger-1 opening and slip, across all training and target episodes.

```python
def integrator(A7, speed=0.2):
    c=np.zeros_like(A7); cur=0.0
    for t in range(A7.shape[-1]):
        cur=np.clip(cur+speed*np.sign(A7[t]),-1,1); c[t]=cur
    return c
C_tr=np.array([integrator(A_tr[i,:,7]) for i in range(100)]); C_tg=np.array([integrator(A_tg[i,:,7]) for i in range(20)])
# check the model: finger width velocity vs integrator state in free air (t<40), both envs
for nm,O,C in [('train',O_tr,C_tr),('target',O_tg,C_tg)]:
    w=O[:,:,60]-O[:,:,61]
    # quasi-static: width vs c in steps 5..40
    X=C[:,5:40].ravel(); Y=w[:,5:40].ravel()
    print(nm,"corr(width, c) steps5-40:", np.corrcoef(X,Y)[0,1].round(3), " slope", np.polyfit(X,Y,1).round(4))
# window stats
def win_feats(O,C,S,eps,lo=-5,hi=15,lo2=0,hi2=40):
    rows=[]
    for i in eps:
        t=S[i,1]
        if t<0 or t+hi2>=500 or t+lo<0: continue
        rows.append((i, C[i,t+lo:t+hi].mean(), C[i,t+lo:t+hi].min(), O[i,t+lo2:t+hi2,60].max(), O[i,t+lo2:t+hi2,60].mean()))
    return pd.DataFrame(rows,columns=['ep','c_mean','c_min','q1max','q1mean'])
F_tr=win_feats(O_tr,C_tr,S_tr,range(100)); F_tg=win_feats(O_tg,C_tg,S_tg,range(20))
print("train: c_mean",F_tr.c_mean.mean().round(3),"slip(q1max>0.037) frac",(F_tr.q1max>0.037).mean().round(3)," corr(c_mean,q1mean)",np.corrcoef(F_tr.c_mean,F_tr.q1mean)[0,1].round(3))
print("target: c_mean",F_tg.c_mean.mean().round(3),"slip frac",(F_tg.q1max>0.037).mean().round(3)," corr(c_mean,q1mean)",np.corrcoef(F_tg.c_mean,F_tg.q1mean)[0,1].round(3))
allF=pd.concat([F_tr.assign(env='tr'),F_tg.assign(env='tg')])
allF['cbin']=pd.cut(allF.c_mean,[-1.01,-0.3,0.0,0.3,0.6,1.01])
print(allF.groupby(['env','cbin'],observed=True).agg(n=('ep','size'),q1mean=('q1mean','mean'),slip=('q1max',lambda x:(x>0.037).mean())).round(3))
```