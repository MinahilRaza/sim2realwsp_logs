HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) destabilises the feedback through joints 0, 2, 4 and 6 (lateral, yaw and wrist corrections). The resulting ~9-step limit cycle wobbles the approach, triggers the gripper at random heights and opens it during hold.

Scaling only the rows 0, 2, 4, 6 (plus 5) keeps approach direction at cos 0.997-0.999 (p10 ≥ 0.93). The z table stays the same as the original's, so the trained descent and close/lift timing survive, while the spectral radius drops to p90 ≤ 1.00 in approach, grasp and hold. Uniform scaling could not do both. I now test this fix under a wider set of states (including target failures) and plant uncertainty (delay 1-3, kp 30-50). I also estimate the lateral tracking lag from the lower gain: I perturb the lateral position, measure the vy response (stiffness), and use the drift rate to estimate the extra y offset at closing. A margin below ~10 mm of added lag and rho ≤ 1.02 across the uncertainty would support it.

```python
Wc1=rows(Wo,gl(.4,.5)); Wc2=rows(Wo,gl(.5,.5)); Wc3=rows(Wo,gl(.4,1.))
rs=np.random.RandomState(3)
tgt=ta['obs'].reshape(-1,60); tgt=tgt[rs.choice(len(tgt),150,replace=False)]
def rob(Wc,S_,held):
    o_=[]
    for d,kp in [(1,37.5),(2,30),(2,37.5),(2,45),(3,37.5),(2,50),(0,50)]:
        s=scan(Wc,S_,held,kp,d); o_.append('d%d kp%g med %.2f p90 %.2f'%(d,kp,s[0],s[1]))
    return ' | '.join(o_)
for nm,Wc in [('orig',Wo),('lat.4 j5.5',Wc1),('lat.5 j5.5',Wc2),('lat.4',Wc3)]:
    print(nm,'target-recorded states (held approx by cube z):'); 
    hh=tgt[:,2]>.84
    print('  approach/grasp:',rob(Wc,tgt[~hh][:60],False)); print('  hold:',rob(Wc,tgt[hh][:60],True))
# lateral stiffness and lag: perturb y by +-5 mm via the joint change that moves only eef y, see vy response
def lat_stiff(Wc,X,dy=.005):
    r=[]
    for o in X:
        J=Jac(o[10:17])[:3]; dq=np.linalg.pinv(J)@np.array([0,dy,0]); Xp=np.repeat(o[None],2,0)
        for k,s in enumerate((1,-1)):
            o2=o.copy(); o2[10:17]+=s*dq; o2[17:24]=np.cos(o2[10:17]); o2[24:31]=np.sin(o2[10:17]); o2[45:48]+=J@dq*s; o2[48:56]+=Jac(o[10:17])[3:]@dq*s; o2[7:10]-=J@dq*s
            Xp[k]=o2
        v=np.clip(policy_forward(Wc,Xp)[5][:,:7],-1,1); vy=.141*np.array([(Jac(o[10:17])@a)[1] for a in v])*1e3/20
        r.append(-(vy[0]-vy[1])/(2*dy*1e3))
    return np.array(r)
for nm,Wc in [('orig',Wo),('lat.4 j5.5',Wc1),('lat.5 j5.5',Wc2)]:
    s=lat_stiff(Wc,ap); s2=lat_stiff(Wc,gr); print(nm,'lateral restoring rate (1/step) approach',np.round([np.percentile(s,p) for p in (10,50,90)],3),'grasp',np.round([np.percentile(s2,p) for p in (10,50,90)],3))
print('train y-offset |g2c y| mm (t=0,30,60,80):',[round(1e3*np.abs(tr['obs'][:,t,8]).mean(),1) for t in (0,30,60,80)],'max',[round(1e3*np.abs(tr['obs'][:,t,8]).max(),1) for t in (0,30,60,80)])
print('target y-offset |g2c y| mm:',[round(1e3*np.abs(ta['obs'][:,t,8]).mean(),1) for t in (0,30,60,80)])
```