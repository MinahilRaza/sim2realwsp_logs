HYPOTHESIS: the target cube is ~17-20% larger and heavier; when held, the finger readings are wider and asymmetric (finger 2 ≈0.45 cm more open than finger 1), and the network's untrained response to the asymmetric (common-mode) finger direction suppresses its lift command, so the heavier cube hovers lower and sags below 0.84 m; a secondary mode is a finger landing on top of the wider cube due to uncorrected lateral error along the finger axis.

Edit A (projecting the finger-position and finger-velocity input weights onto their antisymmetric part, so the network reads only the opening) behaves exactly as predicted: approach actions change by <0.003, training-hover actions by 0.004 on average, while the target-hover lift command rises from 0.00043 to 0.00058 (eps 10/15: 0.00044→0.00065, 0.00040→0.00061), i.e. roughly a +1 cm shift of the equilibrium, with the gripper command unchanged. Next I test adding the opening remap (Edit B, affine about the fully-open limit with slopes 1.258/1.4, physically the inverse cube-size ratio for face-aligned grasps) on top of A, and check its side effects: training-hover lift command (how much higher would the training policy hover — is that still in-distribution given the max heights seen in training?), the frequency of release commands (a7<0) during holding, and onset actions. The best combination should maximise the target hover lift command while keeping release frequency and approach behaviour unchanged.

```python
def build(s_open=1.0, antisym=True):
    W0n = W0o.copy(); b0n = load_original('b0').copy()
    if antisym: W0n = antisym_fingers(W0n)
    if s_open != 1.0:
        shift = np.zeros(256)
        for j, lim in [(56,0.04),(57,-0.04)]:
            c = (1-s_open)*lim
            shift += W0n[:,j]*((s_open*mu[j] + c - mu[j])/sd[j]); W0n[:,j] = W0n[:,j]*s_open
        for j in [58,59]:
            shift += W0n[:,j]*((s_open*mu[j]-mu[j])/sd[j]); W0n[:,j] = W0n[:,j]*s_open
        b0n = b0n + shift
    return with_edit(W0n, b0n)
print('max eef z / cube z seen in training hover (succ):', otr[succ_tr,100:,47].max().round(3), otr[succ_tr,100:,2].max().round(3), ' 95th pct eefz:', np.quantile(otr[succ_tr,100:,47],0.95).round(3))
def release_frac(Wd, O): return (act_w(Wd,O)[:,7] < 0).mean()
for s in [1.0, 1.258, 1.4, 1.6]:
    Wd = build(s)
    print('--- A + B(s=%.3f) ---' % s)
    for n,O in sets.items():
        A2 = act_w(Wd,O); A1 = base[n]
        print('  %-16s mean|da|=%.4f  vz %.5f->%.5f  a7 %+.3f->%+.3f  release %.2f->%.2f' % (n, np.abs(A2-A1).mean(), vz(A1).mean(), vz(A2).mean(), A1[:,7].mean(), A2[:,7].mean(), (A1[:,7]<0).mean(), (A2[:,7]<0).mean()))
    print('  target eps 10,15 vz:', np.round([vz(act_w(Wd, otg[i,-100:,:])).mean() for i in [10,15]],5), ' min over held eps:', np.round(min(vz(act_w(Wd, otg[i,-100:,:])).mean() for i in held_eps),5))
```