HYPOTHESIS: The target cube is roughly 3× heavier. The policy's lift drive, gated by its own "holding" units (h1 units 125/64), carries an implicit payload compensation for the light cube. Marginal grasps (e.g. ep 6, gripper closed 1.1 cm above the cube centre, holding units only half on, mean lift command ≈ +2.6 mm/step) therefore stall at the height where that command just balances the heavy cube, and normal holds sag and slip lower.

The trace shows units 125/64 switching to "holding" right as the fingers close on the cube (train ep 6, t≈98-102), before lift-off. Unit 218 switches only once the cube is above ~0.84 m. So 125/64 are the right gate for a load term. In target ep 6 they only half switch on (125 ≈ +0.4…+0.8, 64 ≈ 0…+0.6) and the lift command chatters around a mean that just balances a heavy cube, consistent with a stall caused by payload weight. Before building the feed-forward edit, I want an independent check that the hold command really is payload weight. Within training, cube mass varies by (22/20)³ = 1.33× with cube size, so the sustained hold command should grow with half-size³ in both datasets, and the target/training ratio at equal size gives the mass ratio. A positive slope in training plus a target intercept/slope ≈ 3× would confirm the heavier-cube diagnosis independently of matching.

```python
def size_and_hold(O,A,n):
    res=[]
    for i in range(n):
        half = O[i,15:40,2].mean()-0.80
        m=O[i,200:,2]>0.845
        if m.sum()<100: continue
        u = (J@(0.05*A[i,200:,:7][m].mean(0)))
        res.append((i,half,u[0],u[2], O[i,200:,47][m].mean()))
    return np.array(res)
st=size_and_hold(Otr,Atr,100); sg=size_and_hold(Otg,Atg,20)
print('train n',len(st),'half range', st[:,1].min().round(4), st[:,1].max().round(4))
for nm,s in [('train',st),('target',sg)]:
    v=s[:,1]**3/(0.021**3)
    cz_=np.polyfit(v,s[:,3],1); cx_=np.polyfit(v,s[:,2],1)
    print(nm, 'uz vs (half/0.021)^3 slope %.5f intercept %.5f corr %.2f | ux slope %.5f int %.5f corr %.2f'%(cz_[0],cz_[1],np.corrcoef(v,s[:,3])[0,1],cx_[0],cx_[1],np.corrcoef(v,s[:,2])[0,1]))
# matched ratio
common=[int(i) for i in sg[:,0] if i in st[:,0]]
rt=[sg[sg[:,0]==i][0,3]/st[st[:,0]==i][0,3] for i in common]
print('matched uz ratio target/train', np.round(rt,2), 'median', np.median(rt).round(2))
```