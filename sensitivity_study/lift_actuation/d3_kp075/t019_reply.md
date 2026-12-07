HYPOTHESIS: The 3-step delay makes the joint loops (mainly 0,2,4,6) oscillate slowly, and a7 is driven into "open" runs long enough to release the cube. How long "long enough" is needs correcting, and whether the in-plane ×0.8 I saved is harmless for the approach path has not been shown.

The integrator test refutes my threshold. With fingers closed, a7<0 runs of 5 steps never open the hand (max growth 1.8 mm, n=19), runs of 6 do so in 21% of cases, and only runs of 7 or more always do (25 of 25). The 5 came from memory and was wrong, so "15 of 18 drops" must be recounted at ≥7; reading run 12's table gives 13 of 18. Run 18 also shows 5910 single-step runs in train against 8 longer ones, which fits the fast-chatter picture, and some target runs of length 1–3 have large growth (10–17% above 4 mm) that I cannot explain yet; they may be consecutive runs close together. There is a second claim I used to save the edit without testing: that g_inp=0.8 slows the x approach "by at most about 10%". That was a guess from the a3 saturation. Forward speed is a difference of large joint 1, 3 and 5 terms, so a 20% cut on unsaturated rows can move vx by far more, and x is exactly where the target already lags (2.6 cm at first close even with wobble removed). I will compute the commanded eef velocity J(q)·0.138·clip(a) at recorded reach and near states for three settings (original, lateral only, lateral + in-plane 0.8), with the path slope vx/vz, and recount the runs at ≥7. The in-plane scale has only linear-loop support, so if it shifts vx or the slope materially I will remove it and go back to lateral-only.

```python
# (1) recount with the measured threshold (>=7), and keep 5 for comparison
for L in (5,7):
    print('threshold',L,': raw %d, lateral smoothed %d, in-plane smoothed %d, all smoothed %d'%(longruns(a_raw,ls,L),longruns(a_sm,ls,L),longruns(a7s(np.array([wobble_free_set(OGa[e],INP) for e in range(20)])),ls,L),longruns(a7s(np.array([wobble_free_set(OGa[e],LAT+INP) for e in range(20)])),ls,L)))
cnt={5:0,7:0}; nd=0
for e in range(20):
    for a,b in lift_drop(OGa[e]):
        if b is None: continue
        nd+=1; m_=max(runs(AGa[e,max(a,b-25):b,7]<0) or [0])
        for L in cnt: cnt[L]+=int(m_>=L)
print('target drops',nd,'preceded by a7<0 run >=5:',cnt[5],' >=7:',cnt[7])
# short-run outliers: what precedes the large openings after runs of length 1-3? (was the hand already opening / other open run within 10 steps)
near=0; tot=0
for e in range(20):
    fw_=OGa[e,:,56]-OGa[e,:,57]; a7=AGa[e,:,7]; t=60
    while t<480:
        if a7[t]<0 and a7[t-1]>=0 and 0.015<fw_[t]<0.05:
            L=1
            while t+L<490 and a7[t+L]<0: L+=1
            if L<=3 and t+L+13<500 and fw_[t:t+L+13].max()-fw_[t]>0.004:
                tot+=1; near+=int((a7[max(0,t-12):t]<0).sum()+(a7[t+L:t+L+10]<0).sum()>=4)
            t+=L
        else: t+=1
print('short runs (L<=3) with growth >4 mm:',tot,' of which another >=4 open steps lie within 12 steps before / 10 after:',near)
# (2) commanded eef velocity for the three settings, per phase, FK Jacobian at each state
def Jpos(q,h=1e-4):
    J=np.zeros((3,7))
    for j in range(7):
        d=np.zeros(7); d[j]=h; J[:,j]=(eefp(q+d)-eefp(q-d))/(2*h)
    return J
def scaled_clip(o,gl,gi):
    g=np.ones(8); g[LAT]=gl; g[INP]=gi; return np.clip(np.asarray(policy_forward(W,o)[-1],float)*g,-1,1)[:,:7]
sets={'orig':(1,1),'lat0.25':(0.25,1.0),'lat0.25+inp0.8':(0.25,0.8)}
print('J_pos columns for joints 1,3,5 (rows x,y,z) at a mid-reach train state:\n',Jpos(OTa[14,50,F['joint_pos']])[:,INP].round(3))
for nm,O,ts_ in [('train matched',OTa[idx],[20,40,60,80]),('target recorded',OGa,[20,40,60,80]),('target wobble-free',np.array([wobble_free_set(OGa[e],LAT+INP) for e in range(20)]),[20,40,60,80])]:
    for t in ts_:
        o=O[:,t]; Js=np.array([Jpos(q) for q in o[:,F['joint_pos']]]); line=[]
        for k_,(gl_,gi_) in sets.items():
            v=np.einsum('nij,nj->ni',Js,0.138*scaled_clip(o,gl_,gi_)).mean(0); line.append('%s vx %.4f vy %.4f vz %.4f slope %.2f'%(k_,v[0],v[1],v[2],v[0]/v[2]))
        print(nm,'t%d | '%t+' | '.join(line))
for nm,O in [('train matched',OTa[idx])]:
    for t in [88,94,100,108]:
        o=O[:,t]; Js=np.array([Jpos(q) for q in o[:,F['joint_pos']]]); line=[]
        for k_,(gl_,gi_) in sets.items():
            v=np.einsum('nij,nj->ni',Js,0.138*scaled_clip(o,gl_,gi_)).mean(0); line.append('%s vx %.4f vz %.4f'%(k_,v[0],v[2]))
        print(nm,'(grasp/lift) t%d | '%t+' | '.join(line))
```