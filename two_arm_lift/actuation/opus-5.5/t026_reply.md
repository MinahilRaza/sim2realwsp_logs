HYPOTHESIS: robot0's joint damping is halved in the target environment. The exact compensation clip(s·clip(pre) − K·v) would restore the training closed loop almost perfectly, but an in-network edit can only realise clip(s·pre − K·v), so the gain depends on how often robot0's commands are saturated.

With the corrected metric (the k-step map from (q, v) to (q, v)), the analysis is consistent. Over 8 steps the uncorrected policy under the target plant is 0.74 away from its training closed loop. The exact emulation V2 is 0.08 away; the realisable additive form V1 0.55 (0.48 on target states); network edit A matches V1 (0.55/0.49), so freezing 14 units costs little in closed-loop terms. Gain-only C (s = 0.87) gives 0.66, the acceleration-reading correction E is worse than no fix, and C with s = 0.5 gives 0.68. So damping injection is the right mechanism, but saturated commands limit its effect. Next I will compare two physically derived variants of the additive law on both metrics: the discrete-step match (s = 0.87, K = 2.0) and the continuous torque-equivalent law (s = 1, K = Δkd/(kp·T) = 2.83), plus a mixed one (s = 0.87, K = 2.83). I will also break the saturated joint-steps down into "driving" (v in the commanded direction) vs "braking". If one variant clearly narrows the V1–V2 gap without over-damping the unsaturated range, I will pick it; otherwise I stay with the discrete-step match.

```python
def jac_virtual_V1(OB, s, K):
    Jq_u, Jv_u, Ja_u = jac_raw(W, OB); pre = preclip(W, np.array(OB))[:, 0:7]; v = np.array(OB)[:, 40:47]
    z = s*pre - K*v; Jq2, Jv2, Ja2 = s*Jq_u, s*Jv_u - K*np.eye(7)[None], s*Ja_u
    for Jx in (Jq2, Jv2, Ja2): Jx[np.abs(z) > 1] = 0.0
    return Jq2, Jv2, Ja2
def v_mismatch_law(d, law):
    o = d['obs'].reshape(-1,119); pre = preclip(W, o)[:, 0:7]; v = o[:, 40:47]; a_orig = np.clip(pre,-1,1)
    v_star = TR[2]*0.05*a_orig + TR[3]*v; a_new = law(pre, v)
    return np.sqrt(((TG[2]*0.05*a_new + TG[3]*v - v_star)**2).mean())
for (s_, K_) in [(0.87, 2.0), (1.0, 2.83), (0.87, 2.83)]:
    law = lambda pre, v: np.clip(s_*pre - K_*v, -1, 1)
    line = 'V1 s=%.2f K=%.2f  one-step v-mismatch train %.4f target %.4f |' % (s_, K_, v_mismatch_law(tr, law), v_mismatch_law(tg, law))
    for lab_, OB in [('train', OBS_free_tr), ('target', OBS_free_tg)]:
        Mref = closed_loop_M(*JC[(lab_,'orig')], kd=14.14); Jx = jac_virtual_V1(OB, s_, K_)
        Mt = closed_loop_M(*Jx, kd=7.07); Mtr = closed_loop_M(*Jx, kd=14.14)
        line += ' %s qv k8 tgt-plant %.3f trn-plant %.3f' % (lab_, np.median(mdist_qv(Mt,Mref,8)), np.median(mdist_qv(Mtr,Mref,8)))
    print(line)
# saturation categories on target free states and on all target states
for lab_, o in [('target free', np.array(OBS_free_tg)), ('target all', tg['obs'].reshape(-1,119))]:
    pre = preclip(W, o)[:, 0:7]; v = o[:, 40:47]; sat = np.abs(pre) > 1; drv = sat & (np.sign(v) == np.sign(pre))
    print(lab_, 'saturated %.3f, of which driving %.3f; driving with |pre|>1.6: %.3f; median excess |pre|-1 in sat: %.2f; median |v| when driving %.3f' % (sat.mean(), drv.sum()/sat.sum(), (drv & (np.abs(pre)>1.6)).sum()/sat.sum(), np.median(np.abs(pre[sat])-1), np.median(np.abs(v[drv]))))
```