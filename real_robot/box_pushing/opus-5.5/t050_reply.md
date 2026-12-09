HYPOTHESIS: The main cause is the target controller's ±0.15 velocity cap together with the real Spot's slower response. The two rollout-15 comparisons show that, besides direction distortion, the realised path also differs transiently (the target backs off relatively less: measured vx/vy ≈ -0.9 vs -1.4 in training). The forearm then passes 4-8 cm closer to the box, knocks it the wrong way (e 20° → 31°) and costs the episode its quick one-push solution.

The arm command sequence in target 15 follows the training sequence in the same geometric order, about 2× slower in time. So the arm itself is not out of sync with the base; the arm-triggered decisions remain geometry-driven. The wrong-way knock happened with the forearm point 0.42-0.46 m from the box centre, where training kept about 0.5 m. Before concluding, I want to rule out that the target's observed box centre is offset from the true box (the mocap frame is tilted 5° and sits 1.5 cm high, so a horizontal offset is possible). That would make the policy misjudge where the box surface is. Using box_rot, I will express the forearm point in the box frame and compute its signed distance to the box footprint during pushing contact. In training, contact means forearm force > 5 N. In the target, I will use steps where the box moves more than 3 cm/s and near_box holds, since there are no force sensors. If the target's contact distances match training (e.g. median within ~2 cm), the box observation is unbiased. A systematic shift would indicate a box-centre offset that an input correction could address.

```python
def fore_in_box(O):
    R=O[:,22:31].reshape(-1,3,3); v=O[:,19:22]
    return np.einsum('nji,nj->ni',R,v)   # R^T v : forearm minus box centre, in box frame
def sdist(pb):
    hx,hy=0.355/2,0.6/2
    dx=np.abs(pb[:,0])-hx; dy=np.abs(pb[:,1])-hy
    out=np.hypot(np.maximum(dx,0),np.maximum(dy,0)); inside=(dx<0)&(dy<0); out[inside]=np.maximum(dx,dy)[inside]
    return out
FF=np.concatenate([tr['forearm_force'][k,:int(tr['length'][k]),0] for k in range(100)])
pb_tr=fore_in_box(Otr); sd_tr=sdist(pb_tr)
m_tr=(FF>5)&(np.abs(Otr[:,30])>0.95)
# target: box speed from mocap (smoothed)
sp_tg=[]
for k in range(16):
    p=P[k]; w=15; ker=np.ones(w)/w; tt=p['t'].values
    bx=np.convolve(p['box_pos[0]'].values,ker,'same'); by=np.convolve(p['box_pos[1]'].values,ker,'same')
    sp_tg.append(np.r_[0,np.hypot(np.diff(bx),np.diff(by))/np.maximum(np.diff(tt),1e-3)])
sp_tg=np.concatenate(sp_tg)
pb_tg=fore_in_box(Otg); sd_tg=sdist(pb_tg)
m_tg=(sp_tg>0.03)&Ntg
print('signed dist forearm point -> box footprint (m): train contact(F>5) pct 10/50/90', np.percentile(sd_tr[m_tr],[10,50,90]).round(3), ' n',m_tr.sum())
print('                                                target moving&near pct 10/50/90', np.percentile(sd_tg[m_tg],[10,50,90]).round(3), ' n',m_tg.sum())
m_tr2=(Ntr)&(np.abs(Otr[:,30])>0.95)&(FF>5)
print('train near&F>5', np.percentile(sd_tr[m_tr2],[10,50,90]).round(3))
print('forearm z in box frame: train contact', np.percentile(pb_tr[m_tr,2],[10,50,90]).round(3), ' target', np.percentile(pb_tg[m_tg,2],[10,50,90]).round(3))
```