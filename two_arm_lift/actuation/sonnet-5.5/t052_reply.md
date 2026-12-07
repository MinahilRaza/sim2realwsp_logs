HYPOTHESIS: The target robot0 joint impedance controller has about half the damping on joints 0–3 and 5, while wrist joints 4 and 6 lose less. The linear damping compensation sits inside the action clip, so joints the policy saturates (mainly joint 1, with z ≈ 3 during the reach, and joint 5) over‑speed. Robot0 overshoots its handle and pushes the pot.

All governor variants land within about 2 mm of each other in reach deviation (17.7–20.6 mm at step 39, against 78 mm for the original). A joint‑5 governor removes the joint‑5 error (26→8 mrad) but slightly worsens the one‑step error in the grasp phase (9.9→10.5 mrad/s). Governing every joint makes the one‑step errors clearly worse in all phases. The cause is the soft knee of −K(v − v0·tanh(v/v0)): it already brakes noticeably at normal speeds, about −0.15 at v = 0.1 rad/s for K = 12. Joint 5 is therefore not worth an extra repurposed unit yet.

The remaining question is where G1's residual one‑step error sits. One suspect is the joint‑1 row scale of 0.5: it weakens joint 1 by about 40 % relative to the exact 0.851 whenever the joint is not saturated, as in lift and hold. To check, I will break G1's one‑step error down per joint and phase. I will also tabulate, for several (s1, K) settings, the target top speed of joint 1 at different command levels (z = 1.2–4), the braking at normal speeds, and the linear‑regime gain. If joint 1 dominates the lift/hold error, a setting with s1 closer to 0.851 and an equally effective cap would be better.

```python
ev_g1 = None
a_g1 = CANDS['G1 (gov j1)'](Otr)
v=Otr[:,40:47]
vi=Etr_pj[1,1]*v+Etr_pj[1,2]*0.05*Atr_rec[:,0:7]; vc=Etg_pj[1,1]*v+Etg_pj[1,2]*0.05*a_g1[:,0:7]
vo=Etg_pj[1,1]*v+Etg_pj[1,2]*0.05*Atr_rec[:,0:7]
for k_, m in ph.items():
    print('%-11s G1 per-joint |dv| mrad/s' % k_, (np.abs(vc-vi)[m].mean(0)*1000).round(1), '| orig', (np.abs(vo-vi)[m].mean(0)*1000).round(1))
# steady state top speed for joint1 under target: v = g(clip(s z + c v + gov(v))) with g = 0.1023/(1-0.641)
Eg = disc(50, 0.51); gain_tg = 0.05*Eg[1,2]/(1-Eg[1,1]); Et = disc(50, 1.01); gain_tr = 0.05*Et[1,2]/(1-Et[1,1])
from scipy.optimize import brentq as _br
def vss(z, s1, K, v0, c=-1.93):
    fz = lambda vv: vv - gain_tg*np.clip(s1*z + c*vv + (lim(vv, v0, K) if K > 0 else 0), -1, 1)
    return _br(fz, 0, 1)
print('train top speed joint1: %.3f (clip(z)=1), at z=0.5: %.3f' % (gain_tr, gain_tr*0.5))
for s1, K, v0 in [(0.851,0,0.154),(0.5,0,0.154),(0.5,12,0.154),(0.851,12,0.154),(0.851,30,0.154),(0.7,20,0.154),(0.6,15,0.154),(0.28,0,0.154)]:
    print('s1 %.3f K %4.1f v0 %.3f | vss z=0.5,1,1.2,2,3,4: %s | gov(0.05) %.3f gov(0.1) %.3f | lin gain ratio %.2f' % (
        s1, K, v0, np.array([vss(z, s1, K, v0) for z in [0.5,1,1.2,2,3,4]]).round(3), lim(0.05,v0,K), lim(0.1,v0,K), s1/0.851))
```