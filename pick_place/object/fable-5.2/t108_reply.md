HYPOTHESIS: The target carton is shorter but not narrower, so the policy's timed, height-blind finger closing narrows the fingers to the carton's width before the pads are below its lowered top edge; the fix must block that narrowing without stopping the finger motion that drives the dive.

The two "lifted but failed" episodes confirm the mechanism in detail. In seed 25 the fingers closed to a 15 mm half-gap at 0.3–1.5 cm depth, narrower than any side grasp, so they pinched the carton's top; the carton hung tilted 9–16°, was carried a short way and dropped. In seed 15 the fingers closed at or above the top level, lifted the carton 7.5 cm and lost it, leaving it on its side. Both are closures with narrow fingers at shallow depth, which is exactly what the interlock blocks. Seed 25 also shows that the policy retries after a drop: it re-approached twice and on the third attempt gripped properly at 2.4 cm, so an occasional aborted approach need not end the episode.

One recorded pattern remains to check against the fix: target outcomes were worse for far cartons, where the hand is strongly tilted (7 of 9 above 36° failed). I will split the modelled short-carton approaches by hand tilt and by carton distance from the robot, and compare closure depth, the finger floor while crossing the top, alignment and abort rate between near and far cases. If the far, high-tilt group looks as good as the rest, nothing more is needed; if it shows shallow closures or aborts concentrated there, the depth reading may need a tilt allowance after all.

```python
eps=[e for e in range(100) if first_close_step(tr,e) is not None and first_move(tr,e)>20]
t0s=np.array([max(first_close_step(tr,e)-1,first_move(tr,e)-18,12) for e in eps])
def tilt_table(W,name):
    ro_=kin_rollout2(W,tr,eps,t0s,T=110,milk_z=MZ_T); ob=ro_['obs']; top=Z_FLOOR+TOP_RATIO*(ob[:,:,9]-Z_FLOOR); dep=(top-ob[:,:,51])*100; f=ob[:,:,60]*1000
    rows=[]
    for i,e in enumerate(eps):
        hit=np.where(f[i]<=30)[0]; k1=np.where(dep[i]>=1.0)[0]; kk=int(k1[0]) if len(k1) else f.shape[1]; k0=np.where(dep[i]>=-1.5)[0]; k0=int(k0[0]) if len(k0) else 0
        kref=int(hit[0]) if len(hit) else int(np.argmax(dep[i]))
        sf,sd,tl,_=horiz_geom(ob[i,kref:kref+1]); R=quat_to_R(ob[i,kref:kref+1,52:56]); roll=abs(R[0,2,1])
        if len(hit): dd=dep[i,hit[0]]; cls='shallow' if dd<1.75 else ('good' if dd<=3.3 else 'palm-first')
        else: dd=np.nan; cls='abort' if dep[i,kref:].min()<dep[i,kref]-2.0 else 'approaching'
        mp=tr['obs'][e][5,7:9]; dist=float(np.hypot(mp[0]+0.5,mp[1]+0.1))    # horizontal distance of the carton from the robot base (-0.5,-0.1)
        # upper finger pad depth at closure: site depth minus half-gap * |vertical component of finger axis|
        rows.append((e,cls,dd,tl[0],roll,dist,sf[0]*100,sd[0]*100,f[i,k0:kk].min() if kk>k0 else np.nan,dd-3.0*roll if dd==dd else np.nan,bool(tr['success'][e])))
    return pd.DataFrame(rows,columns=['ep','cls','d30','tilt','roll','dist','fwd','side','fmin_cross','upper_pad_depth','train_succ'])
tD=tilt_table(WD2,'D2')
print('hand tilt at closure vs carton distance: corr %.2f'%np.corrcoef(tD.tilt,tD.dist)[0,1])
for lo_,hi_ in ((0,30),(30,36),(36,42),(42,90)):
    s=tD[(tD.tilt>=lo_)&(tD.tilt<hi_)]; vc=s.cls.value_counts()
    print('tilt %2d-%2d deg: n=%2d | '%(lo_,hi_,len(s))+' '.join('%s %.2f'%(k,vc.get(k,0)/max(len(s),1)) for k in ('shallow','good','palm-first','abort','approaching'))+
          ' | depth at 30 mm med %.2f p10 %.2f | upper-pad depth (site depth - 3 cm*|roll|) med %.2f min %.2f | |roll| med %.2f | |fwd| med %.2f |side| med %.2f | finger floor crossing top min %.1f | train success of these seeds %.2f'%(
          s.d30.median(),s.d30.quantile(.1),s.upper_pad_depth.median(),s.upper_pad_depth.min(),s.roll.median(),s.fwd.abs().median(),s.side.abs().median(),s.fmin_cross.min(),s.train_succ.mean()))
for lo_,hi_ in ((0.55,0.65),(0.65,0.72),(0.72,0.80)):
    s=tD[(tD.dist>=lo_)&(tD.dist<hi_)]; vc=s.cls.value_counts()
    print('carton distance %.2f-%.2f m: n=%2d | '%(lo_,hi_,len(s))+' '.join('%s %.2f'%(k,vc.get(k,0)/max(len(s),1)) for k in ('shallow','good','palm-first','abort','approaching'))+' | depth at 30 mm med %.2f | tilt med %.1f'%(s.d30.median(),s.tilt.median()))
print('abort / approaching cases:'); print(tD[tD.cls.isin(['abort','approaching','shallow'])].round(2).to_string())
# recorded target episodes: tilt at first touch vs outcome, for reference
rows=[]
for e in range(20):
    o=tg['obs'][e].astype(np.float64); fm=first_move(tg,e); sf,sd,tl,_=horiz_geom(o[fm-1:fm]); R=quat_to_R(o[fm-1:fm,52:56]); rows.append((int(tg['seed'][e]),bool(tg['success'][e]),round(tl[0],1),round(abs(R[0,2,1]),2),round(float(np.hypot(o[5,7]+0.5,o[5,8]+0.1)),3)))
print('recorded target (seed, success, tilt deg, |roll|, distance):',sorted(rows,key=lambda r:r[2]))
```