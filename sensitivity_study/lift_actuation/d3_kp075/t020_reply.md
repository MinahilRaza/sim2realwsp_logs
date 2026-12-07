HYPOTHESIS: The 3-step delay makes the joint loops oscillate slowly, with the lateral group (0,2,4,6) the unstable one; a7 is then pushed into "open" runs long enough (≥7 steps) to release the cube. The edit must act on the lateral gain only, because the in-plane scale I saved distorts the approach path.

Two claims of mine are refuted by this run. First, the in-plane ×0.8 does not cost "at most 10%": at matched train reach states it changes the commanded vx by −30% (t20), −16% (t40), −20% (t60) and −38% (t80), and the slope vx/vz from −2.51 to −1.29 at t20 and −0.48 to −0.28 at t80. It also speeds up the descent while the target arm is already behind in x, so the saved in-plane part of the edit has to go; lateral-only leaves vx, vz and slope unchanged (within 0.1%–1%). Second, the threshold matters: with the measured ≥7 steps the raw count is 11 (lateral smoothed 6, in-plane smoothed 4, all joints smoothed 4), and 13 of 18 drops (72%) are preceded by such a run; with only 11 events these shares are uncertain, and in-plane smoothing alone is at least as effective as lateral smoothing at this threshold, so the "lateral first, in-plane secondary" ranking of run 13 (44 → 13 vs 35) holds only for the ≥5 threshold. Short runs with big openings (16 cases) are all explained by other open steps nearby (16 of 16). The lateral-only edit cuts the commanded vy by 4× (train t60: 0.0073 → 0.0012 m/s), so before I re-save it I must check that y alignment is still fast enough. I will fit the y relaxation rate from train data (eef y velocity versus g2c y), predict the y offset at the close time with the gain scaled by 0.25 and by 0.35, and compare with the |x|,|y| offsets at close that led to successful grasps in train and target. If the predicted |y| stays within the observed tolerance I re-save lateral-only, otherwise I raise the scale.

```python
# y relaxation rate (train, free space): actual eef_y velocity vs g2c_y ; same for target (has wobble)
def relax(O,t0,t1):
    vy=(O[:,t0+1:t1+1,46]-O[:,t0:t1,46])/0.05; gy=O[:,t0:t1,8]
    X=np.stack([gy.ravel(),np.ones(gy.size)],1); c,_,_,_=np.linalg.lstsq(X,vy.ravel(),rcond=None); return c,1-np.var(vy.ravel()-X@c)/np.var(vy.ravel())
for nm,O in [('train matched',OTa[idx]),('train all',OTa),('target',OGa)]:
    for t0,t1 in [(10,40),(40,80)]:
        c,r2=relax(O,t0,t1); print(nm,(t0,t1),'v_y = k*g2c_y + c: k %.2f 1/s  c %.4f  R2 %.2f  -> time const %.1f steps (orig), %.1f (g x0.25), %.1f (x0.35)'%(c[0],c[1],r2,20/c[0],20/(0.25*c[0]),20/(0.35*c[0])))
# predicted |y| at first close (t~88, from t0=0 offsets) for matched seeds, g=1,0.25,0.35 using first-order decay at the fitted rate (k from train 40-80)
k=relax(OTa,40,80)[0][0]
y0=OTa[idx,0,8]
for g_ in [1.0,0.35,0.25]:
    print('g',g_,'predicted |y| at t=88: mean %.4f p90 %.4f (orig initial |y| mean %.4f p90 %.4f)'%(np.mean(np.abs(y0)*np.exp(-88*0.05*k*g_)),np.percentile(np.abs(y0)*np.exp(-88*0.05*k*g_),90),np.mean(np.abs(y0)),np.percentile(np.abs(y0),90)))
# tolerance: offsets at first close in train, split by whether that first grasp lifts the cube (cz>0.84 within 60 steps)
def first_grasp(O,A):
    out=[]
    for e in range(len(O)):
        s=A[e,:,7]>0; t=next((t for t in range(40,300) if s[t:t+3].all()),None)
        if t is None: continue
        lifted=bool((O[e,t:t+60,2]>0.84).any()); g=O[e,t,F['gripper_to_cube_pos']]; out.append((lifted,abs(g[0]),abs(g[1]),np.linalg.norm(g[:2])))
    return pd.DataFrame(out,columns=['lifted','|x|','|y|','|xy|'])
for nm,O,A in [('train all',OTa,ATa),('target',OGa,AGa)]:
    D=first_grasp(O,A); print(nm,'n',len(D),'lifted frac %.2f'%D.lifted.mean()); print(D.groupby('lifted')[['|x|','|y|','|xy|']].agg(['mean',lambda s:np.percentile(s,90)]).round(4).to_string())
```