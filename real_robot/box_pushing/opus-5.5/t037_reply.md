HYPOTHESIS: The ±0.15 velocity cap (fixed by Fix A) and the extra base lag are the main differences. The arm and body-pitch differences are real but invisible to the network: the sh1 reading changes actions by ≤ 0.01. I still need to explain the target's frequent over-rotation of the box, which may stem from a different box response (rotation per push) rather than from the command path.

The sh1 counterfactual shows the policy is insensitive to its shoulder-pitch reading (|Δa| ≤ 0.011 for a 0.12 rad shift), so no input correction is needed there. The physical geometry difference cannot be undone, because the commanded sh1 is already at its joint-range clamp. The open question is why the box over-rotates so often in the target (29% of time at e < -5° vs 4.5%). The policy's commands at those moments are often fully saturated, so the cap's direction distortion does not explain all of it. If the real box turns more per unit of translation than the simulated one (contact geometry or friction), the policy's learned push/rotate ratio would overshoot in yaw. To test this, I will compute the box's rotation-per-translation ratio |Δyaw|/|Δxy| over 0.5 s windows where the box moves more than 3 cm, in both environments (mocap smoothed). I will also compute the box translation speed. A much higher target ratio means a box-dynamics difference that command scaling cannot fix. A similar ratio means the over-rotation comes from the push durations, i.e. lag and latching.

```python
def rot_per_trans(bx,by,yaw,dtv,win):
    out=[];spd=[]
    for i in range(0,len(bx)-win,win//2):
        dxy=np.hypot(bx[i+win]-bx[i],by[i+win]-by[i]); dyaw=abs(np.angle(np.exp(1j*(yaw[i+win]-yaw[i]))))
        if dxy>0.03: out.append(np.rad2deg(dyaw)/dxy); spd.append(dxy/(dtv*win))
    return out,spd
rt=[];st_=[];rg=[];sg=[]
for k in range(100):
    n=int(tr['length'][k]); bp=tr['box_pose'][k,:n]
    o,s=rot_per_trans(bp[:,0],bp[:,1],bp[:,2],0.02,25); rt+=o; st_+=s
for k in range(16):
    p=P[k]; w=9; ker=np.ones(w)/w
    bx=np.convolve(p['box_pos[0]'].values,ker,'same'); by=np.convolve(p['box_pos[1]'].values,ker,'same'); yaw=np.unwrap(p['box_yaw'].values); yaw=np.convolve(yaw,ker,'same')
    o,s=rot_per_trans(bx[w:-w],by[w:-w],yaw[w:-w],0.0209,24); rg+=o; sg+=s
print('deg per m translation: train pct 25/50/75/90', np.percentile(rt,[25,50,75,90]).round(0), ' n',len(rt))
print('                       target pct 25/50/75/90', np.percentile(rg,[25,50,75,90]).round(0), ' n',len(rg))
print('box speed in those windows: train median %.3f  target median %.3f'%(np.median(st_),np.median(sg)))
```