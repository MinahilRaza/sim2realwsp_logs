HYPOTHESIS: The target gripper's command slews about 3x more slowly, so closing lasts 14+ steps. Whatever the hand does during that window is stretched 2–3x and accumulates: the early carry along the finger axis and upward, which tips or drags the carton, and the continued descent onto the carton, which tilts it 30–37° in seeds 3, 21 and 22. The underlying problem is that the arm's timing is out of step with the slower gripper.

The gripper-frame analysis shows two fatal drift patterns. First, an early carry: −4 to −6 cm along the finger axis plus 1–3 cm upward by step +14, in seeds 0, 9, 10, 14 and 18 (fail); seeds 6 and 8 only "succeeded" by dragging the carton with one finger. Second, continued descent of 2–4 cm along the approach axis while the fingers slowly close, which tilts the carton in seeds 3, 21 and 22. E1's brake addresses only the first and adds sideways counter-push. A fix that targets the cause more directly is to restore the arm/gripper speed ratio: make the arm act proportionally more gently, so its motion during the longer gripper transitions shrinks to training size at both grasp and release. That only works if the arm action pre-activations are mostly unsaturated (|pre| < 1); otherwise scaling them changes nothing because of the clip at ±1. I will measure how often the seven arm outputs saturate in each segment (approach, closing, hold, release, after) in both environments. I will also check that smaller actions give proportionally slower joints: the fitted per-joint model says joint motion is linear in the action, but I will look for nonlinearity at small actions.

```python
for nm,d in [('TR',tr),('TG',tg)]:
    st={}
    for e in range(d['obs'].shape[0]):
        seg=segments(d,e); pre=out_pre(W,d['obs'][e])[:,:7]
        for s in ['approach','closing','hold','release','after']:
            m=seg==s
            if m.sum()==0: continue
            a=st.setdefault(s,[0,0,[]]); a[0]+=m.sum()*7; a[1]+=(np.abs(pre[m])>1).sum(); a[2].append(np.abs(pre[m]).ravel())
    print(nm,' | '.join(f"{s}: sat {v[1]/v[0]:.2f} median|pre| {np.median(np.concatenate(v[2])):.2f} p90 {np.percentile(np.concatenate(v[2]),90):.2f}" for s,v in st.items()))
# linearity: per-step joint motion vs action magnitude bins (train, steps 5..60)
q=tr['obs'][:,:,14:21]; a=np.clip(tr['actions'][:,:,:7],-1,1)
dq=q[:,6:61]-q[:,5:60]; aa=a[:,5:60]; dqp=q[:,5:60]-q[:,4:59]
res=dq-0.69*dqp
for lo,hi in [(0,0.1),(0.1,0.3),(0.3,0.6),(0.6,0.99),(0.99,1.01)]:
    m=(np.abs(aa)>=lo)&(np.abs(aa)<hi)
    print(f"|a| in [{lo},{hi}): n {m.sum()} mean (dq-0.69dq_prev)/(0.05 a) = {np.mean(res[m]/(0.05*aa[m]+1e-9)):.3f}")
```