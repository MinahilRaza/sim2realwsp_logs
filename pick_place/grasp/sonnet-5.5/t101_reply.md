HYPOTHESIS: The target gripper's integrated command runs about 3x slower, but the policy times its gripper commands for the fast gripper. In training it pre-closes the fingers during the approach (gap 7.9 → 6.6 cm), probably through a feedback loop in which visible finger motion raises its close drive. In the target the fingers respond too weakly to sustain that loop, so the sustained close starts from fully open, contact comes too late, and the policy lifts and carries with open fingers. On release, the matching lag makes it let go too late along the -x sweep.

Run 99 rules out a uniform close bias. Target z7 stays flat around -0.9 for long stretches, so a bias either does nothing (δ=0.25: median lead 2 steps) or closes much too early in some episodes (δ=0.5: 8 of 20 onsets more than 25 steps early, up to 27 cm from the carton).

It also gives a key geometric fact. The target's first sustained close happens where training *starts* pre-closing: hand 9–10 cm from the carton centre, about 10 cm above it. Training pre-closes over about 15 steps of hover. So the difference is not where the policy decides to close, but whether the fingers creep closed during the hover.

My explanation is a loop: a small close pulse moves the fingers, the policy sees finger velocity (and a smaller gap), and closes more. With the slow target gripper the finger velocity is about 2.5x smaller, so the loop gain drops and the creep never starts. If so, E1 (scaling the finger-velocity input back to training scale) restores the loop gain. It would then fix pre-closing as well as the brake, a cause-level fix through the policy's own perception.

This run tests the loop directly. On training hover observations (15 steps before the sustained close), I recompute z7:
- as recorded;
- with finger velocity divided by 2.5 (what the target would show);
- with finger velocity set to 0;
- with the gap reset to fully open;
- with both of the last two.

The loop is confirmed if dividing finger velocity by 2.5 sharply cuts the fraction of hover steps with z7>0.

```python
def z7_of(W,o): 
    _,_,_,_,h1,_=policy_forward(W,o); return h1@W['W2'][7]+W['b2'][7]
H=[]
for e in range(100):
    tc=first_close(tr,e)
    if tc>20: H.append(tr['obs'][e][tc-15:tc])
H=np.concatenate(H); print("hover obs",H.shape)
var={}
var['recorded']=H.copy()
v=H.copy(); v[:,62:64]/=2.5; var['qvel/2.5']=v
v=H.copy(); v[:,62:64]=0; var['qvel=0']=v
v=H.copy(); v[:,60]=0.0397; v[:,61]=-0.0397; var['gap open']=v
v=H.copy(); v[:,60]=0.0397; v[:,61]=-0.0397; v[:,62:64]=0; var['gap open & qvel 0']=v
print("finger qpos sample (recorded) median",np.round(np.median(H[:,60:62],0),4),"| qvel p10/50/90 f0",np.round(np.percentile(H[:,62],[10,50,90]),3),"f1",np.round(np.percentile(H[:,63],[10,50,90]),3))
for k_,o in var.items():
    z=z7_of(W0o,o); zE=z7_of(WC,o)
    print(f"{k_:20s} orig: z7 med {np.median(z):+.2f} frac>0 {np.mean(z>0):.3f} | current edit: med {np.median(zE):+.2f} frac>0 {np.mean(zE>0):.3f}")
# sensitivity split by sign of finger motion (closing vs opening steps)
cl=(H[:,62]<-0.005)  # finger0 closing (assumed negative velocity = closing for finger0)
print("steps with finger0 vel<-0.005:",cl.sum(),"| z7 rec",np.round(np.median(z7_of(W0o,var['recorded'][cl])),2),"qvel/2.5",np.round(np.median(z7_of(W0o,var['qvel/2.5'][cl])),2),"qvel0",np.round(np.median(z7_of(W0o,var['qvel=0'][cl])),2))
op=(H[:,62]>0.005)
print("steps with finger0 vel>+0.005:",op.sum(),"| z7 rec",np.round(np.median(z7_of(W0o,var['recorded'][op])),2),"qvel/2.5",np.round(np.median(z7_of(W0o,var['qvel/2.5'][op])),2),"qvel0",np.round(np.median(z7_of(W0o,var['qvel=0'][op])),2))
```