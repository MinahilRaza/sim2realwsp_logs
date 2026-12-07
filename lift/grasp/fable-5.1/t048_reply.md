HYPOTHESIS: Rigid contacts in the target make the learned grasp geometry fail: the policy closes while sweeping past the cube with a systematic position error (eef ~+3 mm in x, −4.5 mm in y at contact, plus scatter), so with yawed cubes one finger lands on a corner (wedge, y-offset ≈11 mm in ep16/18) or the first-touching finger spins the cube (pop-out), states the training policy never had to handle because fingers simply sank in.

My earlier "contact lag 2 steps" was an artefact of defining contact as the fingers starting to move; in ep0 the fingers actually met the cube ~6 steps after closing began, during which the eef swept another 5 mm in x. I now measure the true contact moment (first cube motion after closing) and the eef offset there, in both environments, and ask whether the offset is a fixed bias, a function of the cube's position (under-/over-reach proportional to the cube's displacement from the centre), or velocity-driven overshoot — each of which points to a different input-pathway edit (constant shift of the perceived cube position, gain on perceived cube displacement, or slowing the approach). I also separate the offset components along the finger-closing axis (world x, given the gripper's 93.7° yaw) and perpendicular to it (world y), since the perpendicular one is what produces wedges. A strong linear relation between contact offset and cube position would favour a gain edit; a pure bias would favour a constant shift; a dominant velocity term would favour reducing the action scale.

```python
def contact_time(o,tc):
    c0=o[tc,0:3]; q0=o[tc,3:7]
    mv=(np.linalg.norm(o[:,0:3]-c0,axis=1)>0.0007)|(np.abs(o[:,3:7]-q0).max(1)>0.005)
    t=np.where(mv&(np.arange(500)>tc))[0]; return t[0]-1 if len(t) else -1
def contact_table(obs,acts,E):
    rows=[]
    for e in range(E):
        o=obs[e]; s=grasp_stats(obs,acts,e); tc=s['t_close']
        if tc<0: continue
        tk=contact_time(o,tc)
        if tk<0: continue
        v=(o[tk,45:47]-o[tk-3,45:47])/3*1000
        rows.append([e,tc,tk,*(o[tk,7:9]*1000),*(o[tc,7:9]*1000),*v,*(o[0,0:2]*1000),fold90(yaw(o[tk,3:7])-eef_xangle(o[tk,48:52])),s['succ'],o[tk,47]-o[tk,2]])
    return np.array(rows,dtype=float)
Ct=contact_table(otr,atr,100); Cg=contact_table(otg,atg,20)
print("train: contact lag mean %.1f steps; offset at contact mean (x,y) %s mm, std %s, |off| mean %.1f"%((Ct[:,2]-Ct[:,1]).mean(),np.round(Ct[:,3:5].mean(0),1),np.round(Ct[:,3:5].std(0),1),np.linalg.norm(Ct[:,3:5],axis=1).mean()))
print("train: offset at t_close mean %s std %s ; eef lateral velocity at contact mean %s mm/step"%(np.round(Ct[:,5:7].mean(0),1),np.round(Ct[:,5:7].std(0),1),np.round(Ct[:,7:9].mean(0),2)))
print("train: eef z - cube z at contact mean %.4f std %.4f"%(Ct[:,13].mean(),Ct[:,13].std()))
# regress contact offset on cube initial position
for k,nm in [(3,'off_x'),(4,'off_y')]:
    A=np.hstack([Ct[:,9:11],np.ones((len(Ct),1))]); coef,_,_,_=np.linalg.lstsq(A,Ct[:,k],rcond=None); pred=A@coef
    print("%s = %.3f*cube_x + %.3f*cube_y + %.2f ; R2 %.2f ; resid std %.1f mm"%(nm,coef[0],coef[1],coef[2],1-((Ct[:,k]-pred)**2).sum()/((Ct[:,k]-Ct[:,k].mean())**2).sum(),(Ct[:,k]-pred).std()))
print("train cube init pos std (x,y) mm:",np.round(Ct[:,9:11].std(0),1))
print("target: lag %.1f; offset at contact mean %s std %s"%((Cg[:,2]-Cg[:,1]).mean(),np.round(Cg[:,3:5].mean(0),1),np.round(Cg[:,3:5].std(0),1)))
print(" ep  tc  tk  offx offy relyaw succ")
for r in Cg: print("%3d %3d %3d %6.1f %6.1f %6.1f %d"%(r[0],r[1],r[2],r[3],r[4],r[11],r[12]))
# training failures vs offset_y and relyaw
f=Ct[:,12]==0; print("train fails: off_y",np.round(Ct[f,4],1)," off_x",np.round(Ct[f,3],1)," relyaw",np.round(Ct[f,11],0))
print("train succ |off_y| pct50/90:",np.percentile(np.abs(Ct[~f,4]),[50,90]))
```