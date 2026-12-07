HYPOTHESIS: a 2-step action delay plus a ~1.25x stiffer joint controller makes the policy's high-gain loop unstable (small-signal modes |λ| 1.12–1.36 at period 7–10), and the arm settles into slow limit cycles that spoil the approach, grasp timing and hold.

Friction is ruled out. With the hand commanded closed for at least 8 steps, the slip is 0.016 (target) versus 0.013 mm/step (training). The slip occurs when the hand was recently commanded open (0.147 versus 0.047 mm/step), because delayed chatter gives longer opening runs. The velocity cut restricted to the wobbling joints (0, 2, 4, 5, 6) is neutral in the pregrasp phase (mean changes at most 0.06) and preserves the informative steady velocities of joints 1 and 3. Now I compute the stability of actual edited weight sets on smoothed states: lead only, gain only, and lead + cut + gain. For each I report averaged-gain and per-state eigenvalues at delay 2, as well as at delays 1 and 3 for robustness and delay 0 in training. I expect the combined edit to be the only one stable in all phases including the hold.

```python
def scale_rows(Wt,g):
    W2_=dict(Wt); g8=np.append(np.asarray(g,float),1.0); W2_['W2']=(Wt['W2']*g8[:,None]).astype(np.float32); W2_['b2']=(Wt['b2']*g8).astype(np.float32); return W2_
def osc_max(K,R,d):
    ev=closed_eigs(*K,R,d); ev=ev[np.abs(np.angle(ev))>0.05]; 
    if len(ev)==0: return 0.0,np.inf
    e=ev[np.argmax(np.abs(ev))]; return abs(e),2*np.pi/abs(np.angle(e))
def rep(Wt,label,per_state=True):
    print('==',label)
    for nm in ('reach','pregrasp','hold'):
        o,h=PH[nm]; Ks=[k[:,:7] for k in gains(Wt,o,h)]; K=[k.mean(0) for k in Ks]
        s=' '.join('d%d %.3f/T%.1f'%(d,*osc_max(K,RG,d)) for d in (1,2,3)); s0='train d0 %.3f/T%.1f'%osc_max(K,RT,0)
        ps=np.array([osc_max([k[i] for k in Ks],RG,2)[0] for i in range(0,len(o),max(1,len(o)//25))]) if per_state else np.zeros(1)
        print('  %-8s target: %s | %s | per-state d2 median %.3f, frac<1.03 %.2f'%(nm,s,s0,np.median(ps),(ps<1.03).mean()))
g_w=lambda a,c: a*wob+c*st
P_lead=Plist['lead']; P_cut=Plist['lead+cut_wob']
rep(weights,'original')
rep(scale_rows(weights,o1*.85),'gain .85 (actuator ratio only)')
rep(scale_rows(weights,o1*.5),'gain .5 all joints')
rep(apply_lead(weights,P_lead),'lead only')
rep(apply_lead(weights,P_cut),'lead + cut wob')
rep(scale_rows(apply_lead(weights,P_lead),g_w(.5,1)),'lead + gain .5 wob')
rep(scale_rows(apply_lead(weights,P_cut),g_w(.5,1)),'lead+cut + gain .5 wob, 1 on j1 j3')
rep(scale_rows(apply_lead(weights,P_cut),g_w(.5,.85)),'lead+cut + gain .5 wob, .85 on j1 j3')
rep(scale_rows(apply_lead(weights,P_cut),g_w(.4,.6)),'lead+cut + gain .4 wob, .6 on j1 j3')
```