HYPOTHESIS: the gripper command is integrated by its sign (each positive a7 tightens the grip by 0.2, each negative loosens it), and in the target (heavier or more slippery cube) the policy's hold-phase a7 is not consistently positive, so the squeeze is too weak and the cube creeps or slips out.

The finger closing speed in the data was smooth even for small a7 values (a7 = 0.108 closes as fast as 0.891), which fits a sign-integrating gripper (robosuite PandaGripper format_action: current_action += 0.2*sign(a7), clipped to [-1, 1]); this is a remembered assumption I should check. Joint creep is also larger in the target (slip over 100 steps is about twice as large). I'll reconstruct the gripper state c_t from a7 history, check that it explains finger positions in free space, and then compare the fraction of negative a7 steps and the reconstructed grip state in the held phase.

```python
def recon_c(a7, c0=-1.0, speed=0.2):
    c = np.zeros(len(a7)+1); c[0]=c0
    for t in range(len(a7)):
        c[t+1] = np.clip(c[t] + speed*np.sign(a7[t]), -1, 1)
    return c   # c[t] = state before action t
# check: finger pos vs c in free space for a few eps
e=1
c = recon_c(A_tr[e,:,7])
for t in [0,1,2,3,10,50,84,85,86,87,88,89,90]:
    print(t, 'a7', A_tr[e,t,7].round(2), 'c_before', c[t].round(2), 'c_after', c[t+1].round(2), 'q56', O_tr[e,t,56].round(4), 'q57', O_tr[e,t,57].round(4))
# held-phase sign stats
def hold_stats(d, E, t0=200):
    out=[]
    for e in range(E):
        a7 = d['actions'][e,:,7]
        c = recon_c(a7)
        m = d['is_success'][e,t0:]
        if m.mean()<0.95: out.append((np.nan,)*5); continue
        a = a7[t0:]
        out.append(((a<0).mean(), a.mean(), a.std(), c[t0:500].mean(), c[t0:500].min()))
    return np.array(out)
h_tr = hold_stats(tr,100); h_tg = hold_stats(tg,20)
print('train all: frac a7<0 %.3f, mean a7 %.3f, std %.3f, mean c %.3f, min c %.3f'%tuple(np.nanmean(h_tr,0)))
print('target   : frac a7<0 %.3f, mean a7 %.3f, std %.3f, mean c %.3f, min c %.3f'%tuple(np.nanmean(h_tg,0)))
print('matched first20 train: ', np.nanmean(h_tr[:20],0).round(3))
```