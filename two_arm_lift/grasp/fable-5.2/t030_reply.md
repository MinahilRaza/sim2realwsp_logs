HYPOTHESIS: The policy uses robot0's finger velocity as its "fingers still travelling" signal, which sets the whole hand command during closing (press and hold instead of lift); in the target environment robot0's gripper slews at half rate, so this signal is half as strong, the hand stops pressing and starts lifting before the fingers have clamped handle0, and the grasp is missed or misplaced.

The comparison table favours A at exactly ×2: deviation of robot0's commanded hand motion from the intended reference on target-rate closing is (0.4, 0.8, 1.3) mm/step at ×2 versus (11.2, 5.3, 10.3) unedited, (5.2, 2.2, 4.1) at ×1.5, (4.1, 3.1, 5.3) at ×2.5 and (7.5, 5.1, 8.0) at ×3, a clear minimum at the physical ratio. The unit-level variant restores the vertical component but leaves the sideways one 8.4 off, and B leaves the gate untouched while flipping 13% of target gripper decisions. One open point: the finger-velocity signal carries a sizeable sideways command (about -31 mm/step in x at the reference), and in target the closing lasts twice as long, so I must check that holding this command longer does not carry the hand away. I will measure what the hand actually does during closing in training (displacement and velocity in x, y, z, and the handle offset), and fit the same velocity-response model for x to see whether this command produces motion or just balances a constant offset.

```python
# actual hand motion during closing in training, and x-velocity response model
dxs=[]
for e in range(100):
    cs,f=cs_tr[e],full0_tr[e]
    if cs<=5 or f<=0 or f>150: continue
    de=(obs_tr[e,f,54:57]-obs_tr[e,cs,54:57])*1000; dd=(obs_tr[e,f,13:16]-obs_tr[e,cs,13:16])*1000
    cmd0,_=cart_cmd(raw_tr[e,cs:f]); 
    dxs.append(np.concatenate([[f-cs],de,dd,cmd0.mean(0)]))
dxs=np.array(dxs)
print('TRAIN closing interval: n',len(dxs))
print(' mean duration',dxs[:,0].mean().round(1))
print(' mean eef displacement xyz (mm)',dxs[:,1:4].mean(0).round(1),' std',dxs[:,1:4].std(0).round(1))
print(' mean change of handle offset d0 xyz (mm)',dxs[:,4:7].mean(0).round(1))
print(' mean commanded xyz (mm/step)',dxs[:,7:10].mean(0).round(1))
def v_fit_axis(O,raw,ax,mask_fn,cmdfun):
    X=[];Y=[]
    for e in range(O.shape[0]):
        p=O[e,:,54+ax]; v=np.diff(p)*1000; m=mask_fn(e); c=cmdfun(raw[e])[:,ax]
        for t in range(1,499):
            if m[t]: X.append([v[t-1],c[t],1.0]); Y.append(v[t])
    X=np.array(X);Y=np.array(Y); coef,_,_,_=lstsq(X,Y,rcond=None); pred=X@coef
    return coef,1-((Y-pred)**2).sum()/((Y-Y.mean())**2).sum(),len(Y)
c0fun=lambda r: cart_cmd(r)[0]
for ax,nm in enumerate('xyz'):
    for mn,fn in [('free',m_free),('near',m_near)]:
        coef,r2,n=v_fit_axis(obs_tr,raw_tr,ax,fn,c0fun)
        print(f" axis {nm} {mn}: v_next={coef[0]:.3f} v + {coef[1]:.4f} cmd + {coef[2]:+.3f}; R2 {r2:.2f}; steady gain {coef[1]/(1-coef[0]):.3f}; zero-motion cmd {-coef[2]/coef[1]:+.1f} mm/step (n={n})")
# mean commanded x and actual x velocity by phase in training: free approach, closing, holding (after success)
for nm,sel in [('approach t=5..15',lambda e:(5,15)),('closing',lambda e:(cs_tr[e],full0_tr[e])),('hold t=300..400',lambda e:(300,400))]:
    C=[];V=[]
    for e in range(100):
        a,b=sel(e)
        if a<=0 or b<=a or b>450: continue
        C.append(cart_cmd(raw_tr[e,a:b])[0].mean(0)); V.append((obs_tr[e,b,54:57]-obs_tr[e,a,54:57])*1000/(b-a))
    print(f" {nm:18s} mean cmd xyz {np.mean(C,0).round(1)}  mean actual vel xyz (mm/step) {np.mean(V,0).round(2)}")
```