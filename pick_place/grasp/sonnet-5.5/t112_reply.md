HYPOTHESIS: The target gripper's integrated command runs about 3x slower, while the policy times its gripper commands for the fast gripper. Its closing→lift behaviour runs on arm cues while the slower fingers are still in transit, so it lifts and carries with open fingers and tips the carton. On release, the long opening dead time makes it let go too late along the -x sweep.

Run 110 shows that E1's effects are spread over many first-layer units, and no small subset carries them. The largest single-unit effects are about 0.16 cm/step in y and 0.03 in z7. A selective 118-unit version would be an arbitrary selection, so I reject it.

On average, full E1 *raises* the close drive during steps 2–6 (z7 +0.24) and reduces carry and lift drive over steps 2–12 (y -0.91 and z -0.70 cm/step), which are the intended directions. The toggling seen in run 108 occurs only in episodes where the original z7 already sat near zero at steps 3–4: seeds 2, 8, 15 and 21, with original values of 0.01–0.17 then about 0. So it is a marginal-case effect, not a systematic suppression.

The remaining choice is the gain k. The measured target/training finger-speed ratios span 2.3 (linear closing rate) to 3 (peak speed). A gain at the lower end might keep most of the hold with fewer marginal flips.

This run compares k ∈ {1.5, 2.0, 2.3, 2.5}, each combined with the release gate:
- target closing episodes newly showing z7<0 at steps 2–5, and the total negative fraction;
- average y and z drive change over steps 2–12;
- training lift mode after contact;
- release landings.

I'll pick the largest k within the physical range that does not add toggling beyond the original policy's own rate.

```python
def make_cand(k, c=1.25):
    W=make_E1(k) if k!=1.0 else {n:W0o[n].copy() for n in NAMES}
    W['W2']=W['W2'].copy(); W['b2']=W['b2'].copy()
    W['W2'][7,235]-=c; W['b2'][7]-=c*0.99
    return W
zO=[z7_of(W0o,tg['obs'][e][first_close(tg,e)+2:first_close(tg,e)+6]) for e in range(20) if first_close(tg,e)>0]
for k in [1.0,1.5,2.0,2.3,2.5]:
    W=make_cand(k)
    zN=[z7_of(W,tg['obs'][e][first_close(tg,e)+2:first_close(tg,e)+6]) for e in range(20) if first_close(tg,e)>0]
    newneg=sum(1 for a,b in zip(zO,zN) if (b<0).sum()>(a<0).sum()); fewer=sum(1 for a,b in zip(zO,zN) if (b<0).sum()<(a<0).sum())
    negsteps=sum((b<0).sum() for b in zN)
    _,_,_,_,h1k,outk=policy_forward(W,OBS); am=Jm(np.clip(outk,-1,1))-base_arm
    l_=[]
    for e in range(100):
        tc=first_close(tr,e); g=tr['phase_first_step'][e][1]
        if tc<0 or g<0 or g>tc+8: continue
        l_.append(lift_score(W,tr['obs'][e][tc+9:tc+13]).mean())
    n,inn,spur,dcl=release_eval(W,'TARGET')
    print(f"k={k:.1f}: TARGET steps2-5 z7<0 steps total {negsteps} (orig {sum((a<0).sum() for a in zO)}), eps with more neg {newneg}, fewer {fewer} | dy {am[:,1].mean():+.2f} dz {am[:,2].mean():+.2f} cm/step | TRAIN lift-after-contact {np.median(l_):.2f} | target landed {inn}/{n}")
```