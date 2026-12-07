HYPOTHESIS: robot0's gripper in the target environment actuates at about 0.53× the training speed, so the trained arm schedule lifts before robot0's fingers have closed. The resulting off-centre or lifted-away grasps make robot0 lose or release the handle (target seeds 53, 65, 72, 73, 79, 28). The slow gripper is not otherwise harmful.

The failure profiles split cleanly by cause. Training-only failures (20, 36, 57, 78, partly 11 and 68) are robot1 drops: robot1 commands open (a15 down to −0.57) while robot0 still holds. Robot1 and its gripper are unchanged in target, so their success in target is most likely chaotic divergence, not something the slow gripper buys. The target-only failures are robot0 events. In 73 and 79 robot0 commands open during the hold (a7 = −1.0, 354 and 201 steps negative) after its fingers closed to 0.008-0.02, narrower than a normal grasp, i.e. a slipped or fingertip grasp. In 53 and 28 robot0 never secures the handle. So the anticipation fix targets the right mechanism. Its net value, though, depends on not adding high closes, which fail about 70% of the time, against roughly 9 points of env-caused failures. I will look at the high closes that best_3 creates in non-hover episodes (9% versus 1% for the original). For each I will check yaw, height above the handle and descent speed before closure, to see whether they come from the 0.55 amplitude at negative yaw or from a distinct approach pattern a gate could exclude.

```python
gs_b3,_ = sim_gripper(Wc3, obs_tr, rg, ag); gs_35,_ = sim_gripper(two_term(0.35,17,0), obs_tr, rg, ag)
h_b3 = hz_at_close(Wc3, obs_tr); h_35 = hz_at_close(two_term(0.35,17,0), obs_tr); h_or = hz_at_close(W_orig, obs_tr)
for lab, msk in [('yaw<0', yrel<0), ('yaw>=0 nonhov', (yrel>=0)&~hov_ep), ('hover', hov_ep)]:
    print(f'{lab:14s} n={msk.sum():3d} | orig high {np.mean(h_or[msk]<-0.012):.2f} mid {np.mean((h_or[msk]>=-0.012)&(h_or[msk]<-0.005)):.2f} | best3 high {np.mean(h_b3[msk]<-0.012):.2f} mid {np.mean((h_b3[msk]>=-0.012)&(h_b3[msk]<-0.005)):.2f} | F1g.35 high {np.mean(h_35[msk]<-0.012):.2f} mid {np.mean((h_35[msk]>=-0.012)&(h_35[msk]<-0.005)):.2f}')
print('best3 high episodes (non-hover first):')
for e in np.where(h_b3<-0.012)[0]:
    op=np.where(gs_b3[e]>0.07)[0]; tc=np.where((gs_b3[e]<0.042)&(np.arange(500)>op[0]))[0][0]
    o=obs_tr[e]; t_tr = np.where(((o[:,65]-o[:,66])<0.042)&(np.arange(500)>op[0]))[0][0]
    print(f'ep {e:3d} hover {int(hov_ep[e])} yaw {yrel[e]:+5.0f} | sim close t {tc} (train real close {t_tr}, lead {t_tr-tc}) | hz@sim {o[tc,15]:+.3f} hz@real {o[t_tr,15]:+.3f} | hz t-10..t: {np.round(o[max(tc-10,0):tc+1:2,15],3).tolist()} | offset@tc-8 {offset(Wc3,o[tc-8][None,None])[0,0]:+.2f} | orig hz {h_or[e]:+.3f} train succ {int(Str[e])}')
```