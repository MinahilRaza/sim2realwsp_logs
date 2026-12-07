HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency, which amplifies the policy's oscillation and lowers the share of positive gripper commands. If the gripper integrates the sign of a7, it then fails to close on the handle, the hand slips along the lever (joint drift about 1.45 times training), and the policy stalls just before the latch.

My last reply had no HYPOTHESIS line, so this is the same block with the required header.

Run 44 showed the joints move along a common direction during the turn. Failing target episodes move about 1.45 times further than training for the same handle progress, while successes move about 1.1 times. That suggests the hand slips relative to the lever, not a separate drift. Failing episodes also leave the fingers fully open (0.040), whereas successes close to about 0.024.

This run first checks my assumption that finger position follows a clipped running sum of sign(a7). It then compares the gripper sign balance and finger opening by handle-angle phase between training, target successes and target failures. A strong correlation, plus a clearly lower sign balance in failures before the latch, would support the grasp mechanism. Similar sign balances would refute it.

```python
def integ(a7, step=0.01, c0=None):
    c = np.zeros(len(a7)+1); c[0] = -1.0 if c0 is None else c0
    for t,a in enumerate(a7): c[t+1] = np.clip(c[t] + step*np.sign(a), -1, 1)
    return c
for name,O,A,e in [('tr',O_tr,A_tr,4),('tg',O_tg,A_tg,3),('tg',O_tg,A_tg,4)]:
    c = integ(A[e,:,7], c0=0.0)
    gq = O[e,:,60]
    print(name, e, 'gq t=0..5', np.round(gq[:5],3), ' corr(gq, ctrl) over 0..120:', np.round(np.corrcoef(gq[1:120], c[1:120])[0,1],3))
    print('   ctrl every 40:', np.round(c[::40],2)); print('   gq   every 40:', np.round(gq[::40],3))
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