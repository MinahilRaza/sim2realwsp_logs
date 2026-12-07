HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. A carton-top-referenced gate that holds the gripper open until the hand is 2 cm below the top, while the carton is in the start bin, fixes the cause.

Below the threshold the policy closes on its own. With open fingers and an upright carton, it commands close in 61–64% of training states at s between −3.5 and −2 cm, and in 75–90% of the few comparable target states. So releasing the gate leads to a prompt close, plus the learned contact reflex if the palm is blocked.

In gate-on pre-grasp states the recorded gripper pre-activation peaks at 6.87, with 125 states above 3.5. K = 8 therefore dominates even the strongest learned reflex inside the gable zone, which is the intent.

The only held-phase interactions (64 states) are grasps that the early close formed inside the gable zone. Only 3% of them had lifted the carton, and under the gate such grasps would not form.

One last scenario to check is recovery from a tipped carton (resting centre at 0.838, computed top 0.876). Here the gate demands a grip-site height below 0.856. I will check whether any training or target success involved grasping a tipped carton, and at what s it was grasped. That tells me whether the gate could block a recovery the policy can actually perform.

```python
for env_,D,E_,z0_ in [('tr',tr,100,0.881),('tg',tg,20,0.862)]:
    ob=D['obs']; ph=D['phases']
    for e in range(E_):
        mzs = ob[e,:,imz]; g = ph[e,:,1]
        tip = np.where(mzs<0.85)[0]
        if len(tip)==0: continue
        t_tip = tip[0]
        later_g = np.where(g[t_tip:])[0]
        if len(later_g)==0: 
            print(env_, e, 'tipped at', t_tip, 'no grasp after; success', bool(D['success'][e])); continue
        tg_ = t_tip+later_g[0]
        s_g = ob[e,tg_,iez]-(2*ob[e,tg_,imz]-0.80)
        print(env_, e, 'tipped at', t_tip, 'grasp after at', tg_, 's at that grasp', round(float(s_g),3), 'mz', round(float(ob[e,tg_,imz]),3), 'lifted later', bool(ph[e,tg_:,2].any()), 'success', bool(D['success'][e]))
```