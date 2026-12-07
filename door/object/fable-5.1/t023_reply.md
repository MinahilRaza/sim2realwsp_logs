HYPOTHESIS: the spring-loaded lever resists the friction-based push learned in training; the hand slides down/off the lever while the fingers close, which removes the policy's "push" cues (open fingers, centred hand), so the push weakens further and the handle springs back; door yaw modulates how fast this happens (positive yaw helped the two successes).

Target outcomes line up with door yaw: all 11 negative-yaw episodes failed with handle peaks of 0.75-1.05, the four episodes with the largest positive yaw reached ≥1.44 and two succeeded, and the successful episodes drove joints 0-2 harder (0.65/0.94/0.42 vs 0.43/0.62/0.17). To settle whether the finger closure is commanded (a7 drift) or forced by contact, I will regress finger-1 velocity on a7 in the target turn phase (an intercept clearly below zero with a7 ≈ 0 means external closing), and compare with training; I will also inspect one episode (ep3) step by step in the long 0.3-0.7 rad plateau. This decides whether an edit of the a7 output pathway could keep the fingers open or whether the policy must be made insensitive to finger closure.

```python
for label,o,a in [('TRAIN',o_tr,a_tr),('TARGET',o_tg,a_tg)]:
    m=turn_mask(o); idx=np.argwhere(m[:,:-1]&m[:,1:])
    a7=a[idx[:,0],idx[:,1],7]; dq1=o[idx[:,0],idx[:,1]+1,60]-o[idx[:,0],idx[:,1],60]; dq2=o[idx[:,0],idx[:,1]+1,61]-o[idx[:,0],idx[:,1],61]
    A=np.c_[a7,np.ones_like(a7)]
    c1=lstsq(A,dq1,rcond=None)[0]; c2=lstsq(A,dq2,rcond=None)[0]
    print(label, f"finger1: dq = {c1[0]:+.5f}*a7 {c1[1]:+.5f} ; finger2: dq = {c2[0]:+.5f}*a7 {c2[1]:+.5f} ; mean a7 {a7.mean():+.3f}; frac a7>0 {(a7>0).mean():.3f}")
e=3
print("TARGET ep3: t hq f1 f2 a7 | eef-handle (xyz) | a[0:7]")
for t in range(60,200,8):
    o=o_tg[e,t]; print(t, f"{o[13]:.2f} {o[60]:.4f} {o[61]:+.4f} {a_tg[e,t,7]:+.2f} |", (-o[10:13]).round(3), "|", a_tg[e,t,:7].round(2))
```