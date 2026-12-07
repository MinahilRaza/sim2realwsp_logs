HYPOTHESIS: The target cube is larger and much heavier. Its unanticipated weight makes the policy's proportional height feedback sag ~0.9 cm during the carry, leaving the cube near or below the 0.84 m threshold. The fix is to add the missing anticipatory torque through the network's own carry-phase units.

All gate candidates are high during the carry (0.88-0.99) but leak during the approach. u218 averages 0.37 in early approach, the 4-unit average 0.11, and both reach ~0.4 at t = 0. Near the cube, some states leak up to 0.5 (p95). With the full feedforward that would put a small upward bias on the approach, which I want to avoid. I will select units more carefully, using both signs: units that stay saturated at one end (|h| > 0.95) through the approach and on-table close, and switch to the other end during the carry in both environments. Next, for every h1 unit I will compute the oriented gate (h·sign + 1)/2. Its statistics: early-approach and near-approach p95 (leak), carry mean and p10 (reliability), empty mean, and the same in the target. I will keep units with low leak and high carry reliability in both environments. A handful of units with approach p95 < 0.05 and carry p10 > 0.6 would give a clean averaged gate.

```python
rows=[]
for u in range(256):
    for sgn in [1,-1]:
        r=dict(unit=u,sign=sgn)
        for lab,H,P in [('t',H1t_r,Pft),('g',H1g_r,Pfg)]:
            g=(sgn*H[:,:,u]+1)/2
            r[f'ae95_{lab}']=np.percentile(g[P==5],95); r[f'an95_{lab}']=np.percentile(g[P==0],95)
            r[f'tab_{lab}']=g[P==1].mean(); r[f'car_{lab}']=g[P==2].mean(); r[f'car10_{lab}']=np.percentile(g[P==2],10); r[f'emp_{lab}']=g[P==3].mean()
        rows.append(r)
U=pd.DataFrame(rows)
U['leak']=U[['ae95_t','an95_t','ae95_g','an95_g']].max(1); U['rel']=U[['car10_t','car10_g']].min(1)
good=U[(U.leak<0.08)&(U.car_t>0.7)&(U.car_g>0.7)].sort_values('rel',ascending=False)
print(good.round(3).to_string())
```