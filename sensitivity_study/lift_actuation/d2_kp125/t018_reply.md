HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10). The arm wobbles and descends about 8 steps too early relative to its lateral convergence (xy error 26 mm versus 12 mm when 14 mm above the cube), so it pushes the cube, grasps badly and later drops it.

In Cartesian terms, full j1 is (−3.4, 0, −4.8) mm/step and full j3 is (+4.8, 0, +2.3). Scaling j3 much below j1 would steepen the descent and lose x convergence, so j3 should keep a gain of at least about 0.8, and j1 should be lowered so it de-saturates earlier near the cube. Uniform lead + cut with wob 0.4, j1 0.6, j3 0.85 is stable in all phases at delays 1, 2 and 3 (hold 0.942, all sampled states below 1.03). The ρ=1 lead on j1/j3 costs hold margin (0.952, 84%). Next I check the anticipation itself. The intended action at t is the original policy's action on the state that actually occurs at t+2, so I compare each variant's output at t with it on training and target recordings. I also check whether the gripper's own closing motion reinforces or cancels the close command, since that loop also has a 2-step delay.

```python
def antic(ob,win,Wt_):
    xt=ob[:,win[0]:win[1]].reshape(-1,60); x2=ob[:,win[0]+2:win[1]+2].reshape(-1,60)
    tgt_=np.clip(raw(weights,x2),-1,1); a=np.clip(raw(Wt_,xt),-1,1); return np.sqrt(((a-tgt_)**2).mean(0)), (a-tgt_).mean(0)
VAR={'orig':weights,'lead.045':apply_lead(weights,P_lead),'lead.045+cut':apply_lead(weights,P_cut),'lead j1j3 .104 + cut':apply_lead(weights,P_pj),
     'lead j1j3 .075 + cut':apply_lead(weights,mkP(ts=.075))}
for nm,ob in [('train smoothed',trs),('target',T.astype(float))]:
    for wn,win in dict(reach=(20,50),pre=(60,88),grasp=(88,100)).items():
        for vn,Wv in VAR.items():
            r,m=antic(ob,win,Wv); print(nm,wn,vn,'rmse',r,'| mean err j1 %.3f j3 %.3f a7 %.3f'%(m[1],m[3],m[7]))
# gripper loop: a7 vs gripper closing state at the trigger moment (train)
d=np.linalg.norm(trs[:,:,7:10],axis=2); first=np.array([np.argmax(tr['actions'][e,60:,7]>0)+60 for e in range(100)])
so=np.array([trs[e,first[e]-1] for e in range(100)]); so=so[(so[:,56]-so[:,57])>.078]; print('n',len(so),'trigger d pcts',np.percentile(np.linalg.norm(so[:,7:10],axis=1),[10,50,90]),'trigger t',np.percentile(first,[5,50,95]))
for wd,vl in [(.0799,0),(.0779,-.0436),(.0734,-.0845),(.0674,-.108),(.0606,-.121),(.0532,-.128),(.046,-.14),(.0425,0)]:
    o=so.astype(float).copy(); o[:,56]=wd/2;o[:,57]=-wd/2;o[:,58]=vl/2;o[:,59]=-vl/2
    r=raw(weights,o); rl=raw(VAR['lead.045+cut'],o); print('width %.4f vel %.3f: a7 pcts10/50/90'%(wd,vl),np.percentile(r[:,7],[10,50,90]),'edited',np.percentile(rl[:,7],[10,50,90]),'frac>0',(r[:,7]>0).mean(),(rl[:,7]>0).mean(),' arm z cmd',np.einsum('ij,nj->ni',J,np.clip(r[:,:7],-1,1))[:,2].mean()*8.7)
```