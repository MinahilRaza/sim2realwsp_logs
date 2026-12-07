HYPOTHESIS: The target delays every action (arm and gripper) by 3 steps (150 ms) and halves the joint controller stiffness (kp about 25 instead of 50, still critically damped), so the high-gain lateral/wrist loop (j0, j2, j4, j6) limit-cycles and the gripper closes prematurely. A change in cube friction or mass on top of this is not yet excluded.

Edit B saved and passes its checks, but I claimed more in run 11 than the numbers support. I wrote that other physical changes are "ruled out", yet that run showed a held slip rate 2.5× higher in the target (median 0.034 vs 0.0134 mm/step, p90 0.123 vs 0.037). I put this down to oscillation without testing it. Seeds 3, 8 and 14 also lost the cube while a7 was mostly positive, which does not fit my "lost after negative a7" reading. The closing-speed comparison there was dominated by steady-state steps and says nothing, and the payload residual came without error bars. Now I will regress slip on arm motion and on delayed gripper command in both environments, compare slip in matched motion and grasp-depth bins, repeat the payload test with per-episode standard errors, and compare finger closing transients. If slip at matched motion is still clearly higher in the target, friction is a live second cause and B does not address it.

```python
rows=[]
for nm,D,k in [('train',tr,0),('target',tg,3)]:
    for e in range(len(D['success'])):
        o=D['obs'][e].astype(float);a=D['actions'][e]
        for t in range(90,490):
            if (o[t-4:t+6,2]>0.845).all():
                slip=np.linalg.norm(o[t+5,7:10]-o[t,7:10])/5*1e3
                w=o[t:t+6,31:38]; ac=o[t:t+6,38:45]; sp=np.linalg.norm(np.diff(o[t:t+6,45:48],axis=0),axis=1).mean()*1e3
                rows.append((nm,e,slip,sp,np.sqrt((ac**2).sum(1)).mean(),np.linalg.norm(np.diff(o[t:t+6,48:52],axis=0),axis=1).mean()*1e3,(a[t-k-6:t-k+5,7]>0).mean(),o[t,9]*1e3,(o[t,56]-o[t,57])*1e3))
S=pd.DataFrame(rows,columns=['env','ep','slip','speed','acc','rot','closefrac','depth','width'])
print(S.groupby('env')[['slip','speed','acc','rot','closefrac','depth','width']].median().round(4).to_string(), S.groupby('env').size().to_dict(), S.groupby('env').ep.nunique().to_dict())
print('corr within env'); print(S.groupby('env')[['slip','speed','acc','rot','closefrac','depth','width']].corr()['slip'].unstack().round(2).to_string())
S['spbin']=pd.cut(S.speed,[0,.5,1,1.5,2,3,10]); S['dbin']=pd.cut(S.depth,[-40,-15,-5,5,20])
print('slip by eef speed bin'); print(S.pivot_table(index='spbin',columns='env',values='slip',aggfunc=['median','count'],observed=True).round(4).to_string())
print('slip by depth x speed'); print(S.pivot_table(index=['dbin','spbin'],columns='env',values='slip',aggfunc=['median','count'],observed=True).round(4).to_string())
# only fully closing windows
Sc=S[S.closefrac==1]; print('closefrac==1'); print(Sc.pivot_table(index='spbin',columns='env',values='slip',aggfunc=['median','count'],observed=True).round(4).to_string())
# payload: per-episode mean residual as joint accel, with SE
for nm,D,k,mod in [('train',tr,0,mod_tr),('target',tg,3,mod_tg)]:
    E=[]
    for e in range(len(D['success'])):
        o=D['obs'][e].astype(float);a=D['actions'][e]; h=[t for t in range(90,498) if (o[t-6:t+2,2]>0.845).all()]
        if len(h)>15: h=np.array(h); E.append(((o[h+1,31:38]-mod['a']*o[h,31:38]-mod['b']*a[h-k,:7]).mean(0))/(mod['b'])*(2.5 if k==0 else 1.25))
    E=np.array(E); print(nm,'payload resid mean',E.mean(0).round(3),'SE',(E.std(0)/np.sqrt(len(E))).round(3),'n',len(E))
# finger closing transient: first sustained sign change to closing from fully open
for nm,D,k in [('train',tr,0),('target',tg,3)]:
    P=[]
    for e in range(len(D['success'])):
        o=D['obs'][e];a=D['actions'][e,:,7]
        for t in range(60,480):
            if o[t,56]>0.0385 and (a[t-k-8:t-k]<0).all() and (a[t-k:t-k+5]>0).all(): P.append(o[t:t+9,56]-o[t,56]); 
    print(nm,'closing transients n',len(P),'mean finger travel mm by step',(1e3*np.mean(P,0)).round(2) if len(P) else None)
```