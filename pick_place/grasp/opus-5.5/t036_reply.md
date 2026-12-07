HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. The policy times its carry by the arm reaching grasp height and decelerating (joint-velocity driven), and its only "fingers not done yet" signal is finger velocity, so with slow fingers it carries before contact. Fix A, which recalibrates the velocity reading, strengthens the wait but only partially.

On the recorded target trajectories at the original carry onset (steps c-1, c), fix A lowers mean carry intent from 27 to 19 mm/step and mean dz from +2.8 to -0.2. It withdraws the carry in 18% of these states (carry in 60% vs 75%), with clear refusals in seeds 3, 10, 12, 18 and 21. This test is biased against fix A, because those states already contain the momentum the original policy built up, but it shows fix A is not a complete fix. Before designing a complementary component, I'll measure how the effect depends on the velocity gain, for robustness reporting and not to tune it. I'll compute the same onset metric and the constructed-sequence metric for k = 2, 3.05 and 4.5, plus the effect on training-environment actions per phase. If the benefit grows smoothly with k and is still far from complete at 4.5, velocity recalibration alone can't make the arm wait reliably, and a second mechanism is needed.

```python
def metrics_for(Wt):
    # onset metric
    m1=[];m2=[]
    for e in range(20):
        f,c,wc,st,wst=classify(O_tg,A_tg,tg['phases'],e,otg_[e])
        if c is None: continue
        for t in [c-1,c]:
            d,_=intent_of(O_tg[e,[t,t+1]],Wt); m1.append(d.mean(0)[1])
        t0=final_close(A_tg,e); seq=construct_seq(O_tg[e,t0])
        nclose=int(np.ceil(((O_tg[e,t0,60]-O_tg[e,t0,61])-0.047)/0.0024))
        d2,_=eval_seq(Wt,seq); m2.append(d2[:max(nclose-1,1),1].mean())
    return np.mean(np.array(m1)>15), np.mean(m1), np.mean(np.array(m2)), np.mean(np.array(m2)>10)
for kk in [1.0,2.0,3.05,4.5]:
    W0x,b0x=make_qvel_scaled(kk); Wx=dict(W_orig); Wx['W0']=W0x; Wx['b0']=b0x
    r=metrics_for(Wx)
    ob=O_tr.reshape(-1,64); dtr_=np.abs(policy_act(Wx,ob)[:,:7]-policy_act(W_orig,ob)[:,:7]).mean()
    print('k=%.2f onset carry frac %.2f mean dy %.1f | constructed pre-contact mean dy %.1f frac>10 %.2f | train mean|da| %.3f'%(kk,r[0],r[1],r[2],r[3],dtr_))
```