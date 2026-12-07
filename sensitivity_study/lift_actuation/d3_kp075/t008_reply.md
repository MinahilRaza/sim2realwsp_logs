HYPOTHESIS: The 3-step action delay (with 0.75× stiffness) makes the lateral joint group (0,2,4,6) unstable: its loop-gain eigenvalues of 0.4–0.8 per step are above the delay limit of about 0.3–0.37. The in-plane group (1,3,5) is stable at its original gain (block rho ≤1.000), so the limit cycle and the gripper chatter come from the lateral rows of W2.

Splitting the analysis gives a clean localisation. The lateral block alone has rho90 of 1.17–1.22 at full gain and 0.967–0.977 at g_lat=0.2–0.3. The in-plane block alone has rho90 of 1.000, or 0.99 at g=0.5. Cross coupling is small compared with the diagonals. In train hold the pre-clip mean of every joint is about 0 (−0.02 for joint 1), so row scaling does not create payload sag: the hold operating point is at a≈0 and the row scale keeps the a=0 surface. That makes lateral row scaling a well-posed edit: the equilibrium and the path are unchanged, only the loop gain is lowered to the value the delay allows.

Before saving I will check three things on data. First, at train states (the intended on-path situations) the scaled lateral outputs should stay small in reach, so the trajectory does not change. Second, at target states the scaled output should have far smaller lateral swings. Third, I need to know how the in-plane and gripper timing is affected by the remaining delay: the close trigger height, the vertical speed at closing, the lowest eef height, and finger width at lift. That decides whether an extra anticipation term for the descent is needed.

```python
# (1)/(2) effect of scaled lateral rows on the clipped action
def act_scaled(O,gl,gi=1.0):
    g=np.ones(8); g[LAT]=gl; g[INP]=gi
    o_=O.reshape(-1,60); outs=np.asarray(policy_forward(W,o_)[-1],float); return np.clip(outs*g,-1,1).reshape(O.shape[:-1]+(8,))
P=lambda e,t: phase(OTa[e,t])
print('lateral action rms on recorded obs (joints 0,2,4,6)')
for gl in [1.0,0.3,0.25,0.2]:
    ag=act_scaled(OGa,gl); at=act_scaled(OTa[idx],gl)
    print('g_lat',gl,'train t15-80 rms',np.sqrt((at[:,15:80][:,:,LAT]**2).mean((0,1))).round(2),'target t15-80 rms',np.sqrt((ag[:,15:80][:,:,LAT]**2).mean((0,1))).round(2),
      'target step-diff rms',np.sqrt((np.diff(ag[:,5:200][:,:,LAT],axis=1)**2).mean((0,1))).round(2))
# (3) closing event statistics in train (first time a7>0 sustained for 3 steps after t>40) and z data
def close_event(O,A):
    out=[]
    for e in range(len(O)):
        s=A[e,:,7]>0; ev=None
        for t in range(40,300):
            if s[t:t+3].all(): ev=t;break
        if ev is None: continue
        o=O[e,ev]; dzdt=(O[e,ev+1,9]-O[e,ev-3,9])/4 if ev+1<500 else np.nan
        out.append((ev,o[9],o[47],o[2],o[56]-o[57],dzdt, np.linalg.norm(o[F['gripper_to_cube_pos']][:2]), abs(o[7]),abs(o[8])))
    return np.array(out)
for nm,O,A in [('train success',OTa[tr['success']],ATa[tr['success']]),('train matched seeds',OTa[idx],ATa[idx]),('target',OGa,AGa)]:
    c=close_event(O,A)
    if len(c)==0: print(nm,'no event'); continue
    print(nm,'n',len(c),'first close: t %.0f, dz %.4f, eefz %.4f, fw %.4f, vz %.5f/step, horizontal offset %.4f (p90 %.4f)'%tuple(np.median(c[:,[0,1,2,4,5,6]],0).tolist()+[np.percentile(c[:,6],90)]))
print('min eef z train',OTa[:,:,47].min(),'target',OGa[:,:,47].min(),'p1 train',np.percentile(OTa[:,:,47],1),'p1 target',np.percentile(OGa[:,:,47],1))
cT=close_event(OTa[tr['success']],ATa[tr['success']])
print('train: eefz at close p5..p95',np.percentile(cT[:,2],[5,50,95]).round(4),' dz p5..p95',np.percentile(cT[:,1],[5,50,95]).round(4))
# after close: lowest eef z within 15 steps and height where the lift starts (train success)
O_s=OTa[tr['success']]; A_s=ATa[tr['success']]
low=[O_s[e,int(c[0]):int(c[0])+15,47].min() for e,c in enumerate(cT[:,[0]]) ] if len(cT)==tr['success'].sum() else None
print('train: lowest eefz in 15 steps after first close p5 p50 p95', None if low is None else np.percentile(low,[5,50,95]).round(4))
# finger width when cube starts to lift (train)
lw=[]
for e in range(len(O_s)):
    i=np.where(O_s[e,:,2]>0.828)[0]
    i=i[i>60]
    if len(i): lw.append(O_s[e,i[0],56]-O_s[e,i[0],57])
print('finger width at lift onset p5 p50 p95',np.percentile(lw,[5,50,95]).round(4))
```