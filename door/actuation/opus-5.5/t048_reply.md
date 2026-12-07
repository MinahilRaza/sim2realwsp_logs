The posture drift is not random. In every group the joints move along the same direction during the turn, with q0, q1 and q5 rising and q2 falling.

- **Amount of motion.** Between handle 0.3 and 1.0, training moves (0.23, 0.32, −0.13, 0.27) rad on joints 0, 1, 2 and 5. Target successes move about 1.1 times that, and target failures about 1.45 times (0.34, 0.47, −0.21, 0.40).
- **Interpretation.** In failures the arm travels further along its turning path for the same handle progress, so the hand is slipping relative to the lever.
- **Speed does not separate them.** Successes and failures reach handle 1.0 at about the same delay (78 vs 81 steps behind training).

The earlier timelines showed failures keep the gripper fully open (0.040), while training and target successes close to about 0.024 by the latch. I recall that robosuite's Panda gripper integrates the sign of a7 (about 0.01 of the range per step). That would make the grasp very sensitive to the sign balance of a chattering a7, which the latency-driven oscillation would upset. I treat this as an assumption, so first I will check that finger position follows the running sum of sign(a7). Then I will compare the gripper sign balance and finger opening by phase across training, target successes and target failures. If the integrator holds and failures fall below the sign balance needed to close before the latch, the grasp is a key part of the failure mechanism.

```python
# 1) check gripper integrator model: gq vs cumulative sign(a7) (clipped integrator, step 0.01 in [-1,1])
def integ(a7, step=0.01, c0=None):
    c = np.zeros(len(a7)+1); c[0] = -1.0 if c0 is None else c0
    for t,a in enumerate(a7): c[t+1] = np.clip(c[t] + step*np.sign(a), -1, 1)
    return c
for name,O,A,e in [('tr',O_tr,A_tr,4),('tg',O_tg,A_tg,3),('tg',O_tg,A_tg,4)]:
    c = integ(A[e,:,7], c0=0.0)
    gq = O[e,:,60]
    print(name, e, 'gq t=0..5', np.round(gq[:5],3), ' corr(gq, ctrl) over 0..120:', np.round(np.corrcoef(gq[1:120], c[1:120])[0,1],3))
    print('   ctrl every 40:', np.round(c[::40],2)); print('   gq   every 40:', np.round(gq[::40],3))
# 2) gripper sign balance by phase
def phase_stats(O, A, eps):
    out = []
    for e in eps:
        hq = O[e,:,13]; s = np.sign(A[e,:,7])
        m1 = (hq>0.05)&(hq<0.6); m2 = (hq>=0.6)&(hq<1.0); m3=(hq>=1.0)&(hq<1.13)
        out.append([s[m1].mean() if m1.any() else np.nan, s[m2].mean() if m2.any() else np.nan, s[m3].mean() if m3.any() else np.nan,
                    O[e, first(hq>0.6),60] if first(hq>0.6)>=0 else np.nan, O[e, first(hq>1.0),60] if first(hq>1.0)>=0 else np.nan])
    return np.nanmean(np.array(out),0)
print('mean sign(a7) in hq [0.05,.6) [.6,1) [1,1.13) | gq at hq=.6, hq=1.0')
print('train   ', phase_stats(O_tr, A_tr, [e for e in range(100) if S_tr[e]]))
print('tg succ ', phase_stats(O_tg, A_tg, succ))
print('tg fail ', phase_stats(O_tg, A_tg, fails))
```