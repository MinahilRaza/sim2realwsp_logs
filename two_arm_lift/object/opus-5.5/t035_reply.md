HYPOTHESIS: The target pot's body is larger (rim/handles +2.8 cm higher, handles 1.4 cm further out; mass ~unchanged). The approach is a feedforward shoulder-forward sweep, joint 1 clipped at +1 until contact. At the grasp configuration, 0.06 rad of shoulder pitch moves the gripper ~3.5 cm down and ~1 cm out, so the taller target handle needs a ~25% smaller shoulder sweep. The unedited sweep instead drives the open gripper onto the pot (target shoulders stall at q1 ≈ 0.33 vs 0.42–0.44 at training grasps). The lift also stops at about the training absolute height, leaving the bottom marginal.

The FK Jacobian at training grasp configurations confirms that joint 1 is the descent joint: per 0.06 rad it gives (out +0.9, lat +0.5, up −3.5) cm for robot0 and (+1.0, +0.5, −2.3) for robot1. In the target the shoulder sweep stops early because of the jam. Only the shoulder row is saturated during the approach, and its pre-activation is ~0 during the hold, so scaling that output row (how strongly the shoulder acts) should mostly affect the approach. I'll test this physically motivated "shorter, slower shoulder sweep" on the model for target and training starts with factors 0.2/0.25/0.3. I'll also compute offline how much the hold-phase vertical command changes on recorded hold states. Target rim clearance near the training value with small hold changes would make this a candidate. Large hold changes would mean it needs phase gating.

```python
def hold_effect(Wt, Oh):
    out=[]
    for r in [0,1]:
        a0_ = policy_act(Wo, Oh); a1_ = policy_act(Wt, Oh)
        d = potframe_cmd(Oh, a1_, r) - potframe_cmd(Oh, a0_, r)
        out.append((d.mean(0)*1000).round(1).tolist())
    return out
Oh_tr = Otr[m_hold][::10]
m_hold_t = np.zeros(To.shape[:2], bool); m_hold_t[:, 150:] = True; m_hold_t &= Ptg[..., 4]
Oh_tg = To[m_hold_t][::5]
for c in [1.0, 0.3, 0.25, 0.2]:
    Wc = scaled_shoulder(Wo, c)
    tT,_ = rollout_fn(lambda o: policy_act(Wc, o), To[:,0], 40); tR,_ = rollout_fn(lambda o: policy_act(Wc, o), Ro[:,0], 40)
    pT0 = np.median(pot_frame(tT,0)[:,[15,20,25,30]]*100,0).round(1); pT1 = np.median(pot_frame(tT,1)[:,[15,20,25,30]]*100,0).round(1)
    print(f'c={c}: TARGET rim r0,r1 {rim_summary(tT)} TRAIN rim {rim_summary(tR)}')
    print(f'      target rel (out,up) s15,20,25,30 r0 {pT0[:,[0,2]].tolist()} r1 {pT1[:,[0,2]].tolist()}')
    print(f'      hold dcmd (out,lat,up) mm train {hold_effect(Wc, Oh_tr)} target {hold_effect(Wc, Oh_tg)}')
```