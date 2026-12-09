HYPOTHESIS: The policy is essentially bang-bang (wz saturated 56-87% of the time, even within 0.1 m of the goal in training). On the robot each saturated burst executes at only 0.15 but with 2-4 times more delay, so the box keeps being rotated or pushed for 0.2-0.45 s after the policy decides to stop. That carries the box yaw past the goal and forces reversals and reverse circling. The clip's removal of proportional braking plays a smaller role, because only 5-24% of commands are in the 0.15-0.3 band.

The band table shows the policy's commands are mostly saturated in both environments, even near the goal (training wz saturated 85% when corner_max < 0.1 m). So a uniform output rescale by 0.5 would change only a minority of commands. Overshoot from saturated pushes plus latency is the more likely driver. Next I'll analyse the yaw-error zero crossings in the target directly. Around each crossing I'll average the yaw error, the box yaw rate, the policy's wz command sign, and forearm proximity from -2 s to +3 s. That shows whether the policy is still pushing the rotation at the crossing, when it reverses, and how far the box keeps turning after it reverses. If the policy reverses its yaw command promptly at or before the crossing but the box keeps rotating 5-15° further, the overshoot comes from delayed execution or coasting. If it keeps commanding rotation well past the crossing, its stopping rule itself is too late for this robot.

```python
prof=[]
for k in range(16):
    p=P[k]; ye=np.degrees(p.yaw_err.to_numpy()); n=len(p); t=p.t.to_numpy()
    yr=np.degrees(yaw_rate(p.box_yaw.to_numpy(),t)); raw=cols(p,'raw',8); near=G['phases'][k,:n,0]
    # crossings: ye goes from >+3 to <-3 or vice versa
    s=np.where(ye>3,1,np.where(ye<-3,-1,0)); last=0; li=-1
    for i in range(n):
        if s[i]!=0:
            if last!=0 and s[i]!=last and i-li<150:
                i0=i
                # find exact zero crossing between li and i
                zc=li+np.argmin(np.abs(ye[li:i+1]))
                if zc-100>=0 and zc+150<n:
                    dirn=-last  # sign of ye after crossing
                    seg=slice(zc-100,zc+150)
                    prof.append(np.c_[ye[seg]*(-dirn)*-1, yr[seg]*dirn*-1, np.sign(np.clip(raw[seg,2],-1,1))*last, near[seg], np.abs(np.clip(raw[seg,1],-1,1))])
            last=s[i]; li=i
prof=np.array(prof); print('n crossings',len(prof))
# convention: before crossing ye has sign 'last'; we flip so pre-crossing ye positive
m=prof.mean(0)
for j in range(0,250,20):
    print(f't={(j-100)*0.02:+.1f}s  ye(pre>0)={m[j,0]:+6.2f}  box yaw rate toward crossing dir={m[j,1]:+6.2f} deg/s  wz cmd same dir as pre-error={m[j,2]:+.2f}  near={m[j,3]:.2f} |vy|={m[j,4]:.2f}')
```