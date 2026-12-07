HYPOTHESIS: The 2-step delay plus the 1.2-1.4x stronger arm turn the arm loops into a limit cycle of about 7 steps. What remains open is whether grasps are lost because of that shaking or because the delayed gripper command opens the fingers while the cube is held.

On training observations the edit leaves the closing onset nearly unchanged (87.84 against 87.94 steps, |g2c| 0.017 in both). On target observations 9 of 20 onsets fall outside the training 5-95% range. That check can't decide much, because the recorded target positions were produced by the original shaking policy (xy offset 0.024 m in failures, 0.017 m in successes, against 0.011 m in training), so it doesn't show where the edited hand would be. I won't count it for or against the edit.

Hand travel over 2 steps at onset is 4.7 mm in training and 13.2 mm in the target. A smooth 1.2x faster arm would imply about 5.7 mm, inside the training onset z spread (-25 to +6 mm). The late gripper looks tolerable, but that is an estimate and not a test. The saved weights are an interim copy, and nothing has been decided on the gripper.

Next I look at the lost grasps directly. For every transition from lifted to not lifted I print the gripper command, gap and hand speed in the preceding steps. I also measure, during steady holds, the fraction of steps commanding open and the longest opening streak, original against edited on the same observations. If drops follow open streaks, the gripper output needs its own edit. If they follow hand motion with the fingers commanded closed, the arm fix is the relevant one.

```python
def streak(x):
    best=cur=0
    for b in x: cur=cur+1 if b else 0; best=max(best,cur)
    return best
ed=current_weights(); ed={k:np.asarray(ed[k],float) for k in NAMES}
a7_tg_e=np.clip(policy_forward(ed,tgo.reshape(-1,60))[5].reshape(20,500,8)[...,7],-1,1); a7_tr_e=np.clip(policy_forward(ed,tro.reshape(-1,60))[5].reshape(100,500,8)[...,7],-1,1)
for nm,o,a,ae,d in (('target',tgo,tg['actions'][...,7].astype(float),a7_tg_e,2),('train',tro,tr['actions'][...,7].astype(float),a7_tr_e,0)):
    ev=[]
    for i in range(o.shape[0]):
        L=o[i,:,2]>0.84
        for t in np.where(L[:-1]&~L[1:])[0]:
            if t<25: continue
            w=slice(t-20,t+1); ev.append((i,t,a[i,w].mean(),ae[i,w].mean(),(a[i,w]<0).mean(),streak(a[i,w]<0),o[i,t-20,56]-o[i,t-20,57],o[i,t,56]-o[i,t,57],np.linalg.norm(np.diff(o[i,t-20:t+1,45:48],axis=0),axis=1).mean()*1e3,np.linalg.norm(o[i,t-10:t+1,31:38],axis=1).mean()))
    print(nm,'drop events',len(ev),'in',len(set(e[0] for e in ev)),'episodes'); 
    for e in ev[:22]: print('  ep %2d t %3d a7 mean orig %.2f edited %.2f | frac open %.2f longest open streak %d | gap -20 %.4f at drop %.4f | hand mm/step %.1f | |qvel| %.2f'%e)
    if len(ev): E=np.array(ev); print('  mean: a7 orig %.2f edited %.2f frac open %.2f streak %.1f gap change %.4f'%(E[:,2].mean(),E[:,3].mean(),E[:,4].mean(),E[:,5].mean(),(E[:,7]-E[:,6]).mean()))
    H=o[:,:,2]>0.85; ho,he,so,se,sc=[],[],[],[],[]
    for i in range(o.shape[0]):
        x=np.where(H[i])[0]
        if len(x)<80: continue
        seg=x[40:]; ho.append((a[i,seg]<0).mean()); he.append((ae[i,seg]<0).mean()); so.append(streak(a[i,seg]<0)); se.append(streak(ae[i,seg]<0)); sc.append((np.diff(np.sign(a[i,seg]))!=0).mean())
    print('%s held phase (>40 steps after lift, n=%d): frac open orig %.2f edited %.2f | longest open streak orig %.1f (max %d) edited %.1f (max %d) | orig sign-change rate %.2f'%(nm,len(ho),np.mean(ho),np.mean(he),np.mean(so),max(so),np.mean(se),max(se),np.mean(sc)))
# what feeds row 7 of the edited net in the held phase: gap, slopes by input group (finite differences on raw row 7), target held states
for tag,SS in (('train held',sample(tro[:, 150:400],60,0,250)),('target held',[tgo[i,t] for i in range(20) for t in range(160,400,40) if tgo[i,t,2]>0.85])):
    if len(SS)==0: continue
    J7=np.array([fdjac(s)[7] for s in SS]); print(tag,'n=%d'%len(SS),'row 7 sensitivity x std per group:',{k:round(float(np.abs((J7*std)[:,s]).sum(1).mean()),2) for k,s in O.items()})
```