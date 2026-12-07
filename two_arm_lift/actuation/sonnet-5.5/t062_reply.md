HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. This nearly doubles the low‑frequency gain from action to joint speed. Saturated reach commands overshoot the handle, and the slow joint‑1 loop in the hold oscillates and drops the pot.

On the recorded target states, functional G1 cuts the one‑step mismatch to the training‑intended motion in every phase, for both successful and failed episodes: reach 31.7→18.8, lift 17.1→12.0, hold 11.3→7.4 on failures. The saved weights keep the reach gain (22.7) but lose much of the lift/hold gain: 15.2 and 11.6 on failures, no better than the original there. Gripper decisions are unaffected: 1–2 % sign flips, almost all near zero, and changes above 0.2 in at most 0.3 % of steps.

So the relay side effect is real. Its size (about 0.04 in action) is far below the exploration noise the PPO policy was trained with. It also barely changes the reach trajectory in the model (19.7 vs 19.0 mm). It behaves as a small state‑dependent perturbation, not as the systematic gain error that destabilises the hold. Its cost grows roughly as √(number of units), so cutting a few relays would not help much.

I will next test the remaining robustness axis: whether G1 still works if the target damping differs somewhat from my estimate. I will run the target reach model with main‑joint zetas of 0.42, 0.52 (estimated) and 0.65, and also with the training‑environment zetas. For each, I report joint‑1 hold gain and closed‑loop pole. A fix that keeps reach deviation well below the original's (about 60–80 mm) and a hold gain between about 0.4 and 1.2 across that band is robust. A sharp degradation at one end would call for a less aggressive setting.

```python
def lf_gain_j1(zt, s1=0.5, K=12.0, v0=0.154):
    E_ = disc(50, zt); g_ = 0.05*E_[1,2]/(1-E_[1,1])
    fz = lambda vv: vv - g_*np.clip(s1*0.3 - 1.93*vv + lim(vv, v0, K), -1, 1)
    vs_ = _br(fz, -1, 1); return vs_/(gtr1*0.3)
def pole_j1(zt, K=12.0, v0=0.154):
    E_ = disc(50, zt); vs = np.linspace(0, 0.35, 200); return (E_[1,1] + 0.05*E_[1,2]*(-1.93 - K*np.tanh(vs/v0)**2)).min(), E_[1,1] + 0.05*E_[1,2]*(-1.93)
for scale in [0.8, 1.0, 1.25, 1.5, 2.0]:
    zt_ = ZTG0.copy(); zt_[[0,1,2,3,5]] = ZTG0[[0,1,2,3,5]]*scale; zt_[4] = 0.94 + (scale-1)*0.36; zt_[6] = 1.11 + (scale-1)*0.34
    SOo,_ = sim_pj(lambda o: policy_act(Worig,o), O0_all, zt_, ZR1); SOg,_ = sim_pj(lambda o: policy_act(Wg1,o), O0_all, zt_, ZR1)
    do = np.linalg.norm(SOo[:,:,54:57]-REF2_O[:,:,54:57],axis=2).mean(0)*1000; dg = np.linalg.norm(SOg[:,:,54:57]-REF2_O[:,:,54:57],axis=2).mean(0)*1000
    pk_o = np.linalg.norm(SOo[:,:,40:47],axis=2).max(1).mean(); pk_g = np.linalg.norm(SOg[:,:,40:47],axis=2).max(1).mean()
    print('zeta main %.2f | orig dev@20/39 %5.1f %5.1f pk %.3f | G1 dev@20/39 %5.1f %5.1f pk %.3f | j1 LF gain G1 %.2f | j1 worst pole %.2f (lin %.2f)' % (
        0.52*scale, do[20], do[39], pk_o, dg[20], dg[39], pk_g, lf_gain_j1(0.51*scale), *pole_j1(0.51*scale)))
```