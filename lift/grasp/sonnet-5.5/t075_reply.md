HYPOTHESIS: the gated edit flips the sign of a7 only where intended, namely premature closes at open fingers with gz < −1.5 cm and the dropped or missed-cube states, and leaves the hold and lift phases alone.

The replay shows 3.5% sign flips in train and 5.4% in target, plus a mean arm change of 0.013 that comes only from removing the five repurposed units. I'll break the flips down by category (gate A, gate B, unexpected), by episode and by phase, and check the arm-action change separately where the gates are off. I need to confirm there are no flips during held states and that the arm deviation is small.

```python
def categorize(O, A_old, A_new):
    fs=(O[:,:,56]-O[:,:,57]); gz=O[:,:,9]; z=O[:,:,2]
    flip = (np.sign(A_new[:,:,7])!=np.sign(A_old[:,:,7]))
    catA = flip&(fs>0.072)&(gz<-0.015)
    catB = flip&(gz<-0.03)&~catA
    other = flip&~catA&~catB
    return flip,catA,catB,other
a_new3 = a_new.reshape(100,500,8); a_old3=a_old.reshape(100,500,8)
fl,cA_,cB_,co_ = categorize(TR_O,a_old3,a_new3)
print('TRAIN flips: total',fl.sum(),' A',cA_.sum(),' B',cB_.sum(),' other',co_.sum(), ' eps with A',cA_.any(1).sum(),' eps with B',cB_.any(1).sum())
held = (TR_O[:,:,2]>0.84)&((TR_O[:,:,56]-TR_O[:,:,57])>0.03)
print('flips while held:', (fl&held).sum(), ' of which B:', (cB_&held).sum(), ' other:', (co_&held).sum())
fl_g,cA_g,cB_g,co_g = categorize(TG_O,a_old_g.reshape(20,500,8),a_new_g.reshape(20,500,8))
print('TARGET flips: total',fl_g.sum(),' A',cA_g.sum(),' B',cB_g.sum(),' other',co_g.sum(), ' eps with A',cA_g.any(1).sum(),' eps with B',cB_g.any(1).sum())
# 'other' flips: where? (steps, eps)
oi = np.argwhere(co_)
print('other flips (train) sample (ep,t):', oi[:15].tolist(), ' n', len(oi))
# arm deviation where gates off vs on
gate_on = ((TR_O[:,:,56]-TR_O[:,:,57]>0.072)&(TR_O[:,:,9]<-0.015)) | (TR_O[:,:,9]<-0.03)
d_arm = np.abs(a_new3[:,:,:7]-a_old3[:,:,:7]).mean(2)
print('mean|d arm|: gates off %.4f  gates on %.4f ; 99th pct off %.3f ; max off %.3f'%(d_arm[~gate_on].mean(), d_arm[gate_on].mean(), np.percentile(d_arm[~gate_on],99), d_arm[~gate_on].max()))
# where is the arm deviation largest (gates off)? by phase
for lo,hi in [(0,30),(30,80),(80,120),(120,200),(200,500)]:
    mm=~gate_on[:,lo:hi]; print(f'  steps {lo}-{hi}: mean|d arm| (off) {d_arm[:,lo:hi][mm].mean():.4f}')
# Predicted closing-time delay for episodes whose original close was at gz<-1.5: steps until recorded gz >= -1.5 (arm proxy)
dl_=[]
for nm_,O,ci in (('tr',TR_O,ci_tr),('tg',TG_O,ci_tg)):
    for _,r in ci.iterrows():
        e=int(r.ep); t=int(r.t_close)
        if r.gz<-1.5:
            gzt=O[e,t:t+30,9]*100; k=np.argmax(gzt>=-1.5) if (gzt>=-1.5).any() else 99
            dl_.append((nm_,e,round(r.gz,1),int(k)))
print('predicted delay (steps) for high closes:', [(a,b,c,d) for a,b,c,d in dl_])
print('median delay', np.median([d for *_,d in dl_]), ' max', max(d for *_,d in dl_))
```