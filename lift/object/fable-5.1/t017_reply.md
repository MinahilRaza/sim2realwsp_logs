HYPOTHESIS: the target cube is ~17-20% larger; during holding the two finger readings become asymmetric and wider than in training (finger 2 more open), and since the network's lift drive responds oppositely to the two fingers (more open finger 2 → much less lift), the lift command is suppressed and the heavier cube hovers lower, sagging below 0.84 m; a secondary mode is a finger landing on top of the wider cube due to uncorrected lateral error along the finger axis.

The finger-wise probe shows the network does not read the finger opening as a sum: on target hover states, opening finger 1 further (q1→0.04) increases lift (0.00065) while opening finger 2 further (q2→−0.04) suppresses it (−0.00012), and closing finger 2 to the training value alone gives 0.00089 — so the lift drive mostly tracks finger 2 (and the asymmetry q1+q2). In the target hold states finger 2 is systematically more open than finger 1 (e.g. 0.0246/−0.029, 0.031/−0.038) whereas training holds are symmetric (0.0202/−0.021), which explains why my symmetric remap barely helped. I will now check where the asymmetry comes from — its distribution in training vs target hold states and its relation to the signed finger-axis offset at grasp onset and to cube size — since the right remap must act on what actually changes in the target (e.g. the offset of the cube between the fingers) rather than the sum.

```python
def hold_asym(o, idxs):
    return np.array([(o[i,-100:,56]+o[i,-100:,57]).mean() for i in idxs])
as_tr = hold_asym(otr, np.where(succ_tr)[0]); as_tg = hold_asym(otg, held_eps)
print('hold asymmetry q1+q2: train mean %+.4f sd %.4f min %+.4f max %+.4f' % (as_tr.mean(), as_tr.std(), as_tr.min(), as_tr.max()))
print('                      target mean %+.4f sd %.4f min %+.4f max %+.4f' % (as_tg.mean(), as_tg.std(), as_tg.min(), as_tg.max()))
# relation with signed finger-axis offset during hold (g2c projected on finger axis) 
def hold_offset(o, idxs):
    out=[]
    for i in idxs:
        fa = finger_axis(o[i,-1,48:52]); g = o[i,-100:,7:10].mean(0)
        out.append(np.dot(g[:2], fa[:2]/np.linalg.norm(fa[:2])))
    return np.array(out)
off_tr = hold_offset(otr, np.where(succ_tr)[0]); off_tg = hold_offset(otg, held_eps)
print('hold finger-axis offset: train mean %+.4f sd %.4f | target mean %+.4f sd %.4f' % (off_tr.mean(), off_tr.std(), off_tg.mean(), off_tg.std()))
print('corr(asym, offset) train %.2f target %.2f' % (np.corrcoef(as_tr,off_tr)[0,1], np.corrcoef(as_tg,off_tg)[0,1]))
print('corr(asym, hs) train %.2f ; corr(asym, hover eefz) train %.2f target %.2f' % (np.corrcoef(as_tr, hs_tr[succ_tr])[0,1], np.corrcoef(as_tr, htr[htr.succ].eefz)[0,1], np.corrcoef(as_tg, htg.eefz.values[held_eps])[0,1]))
# time course of q1,q2 right after grasp in target ep 10 and train ep 10
for name,o,a in [('train',otr,atr),('target',otg,atg)]:
    print(name,'ep10 q1,q2,a7 t=80..110:')
    for t in range(80,112,4): print('   t=%d q1=%.4f q2=%+.4f a7=%+.2f' % (t, o[10,t,56], o[10,t,57], a[10,t,7]))
```