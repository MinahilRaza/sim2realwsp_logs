HYPOTHESIS: drops are not caused by command dips. In 11 of 17 drop events a7 was positive on all 12 preceding steps and c = 1.0, and in the rest there was at most a single negative step. So the squeeze is saturated and the cube slips physically. The lever therefore has to be the grasp quality (height and tilt at acquisition), not the hold command. High closes at gz < −1.5 cm give 50–80% clean grasps vs ≥94% otherwise.

Next I'll test whether the drops also concentrate in high grasps. For every episode with a lift I'll tabulate the drop probability against the closing height gz and against the cube tilt and gz at the moment of lifting. If drops cluster at gz < −1 cm, then delaying the close addresses acquisition failures, drops and the stuck states with one cause.

```python
rows_c=[]
for nm_,O,ci,n in (('tr',TR_O,ci_tr,100),('tg',TG_O,ci_tg,20)):
    for e in range(n):
        r=ci.loc[e]; tl_=int(r.first_lift)
        if tl_<0: 
            rows_c.append((nm_,e,r.gz,np.nan,np.nan,0,0)); continue
        nd=len(drop_events(O,e))
        # first drop after FIRST lift only counts as drop of this grasp
        rows_c.append((nm_,e,r.gz,O[e,tl_,9]*100,float(tilt_deg(O[e,tl_,3:7])),nd,1))
dc=pd.DataFrame(rows_c,columns=['env','ep','gz_close','gz_lift','tilt_lift','n_drops','lifted'])
dc['bin']=pd.cut(dc.gz_close,[-10,-2,-1.5,-1,-0.5,0,1,5])
g=dc[dc.lifted==1].groupby('bin',observed=True).agg(n=('ep','size'),drop_rate=('n_drops',lambda s:(s>0).mean()),mean_drops=('n_drops','mean'))
print(g.round(2).to_string())
dc['tbin']=pd.cut(dc.tilt_lift,[-1,2,4,6,10,90])
print(dc[dc.lifted==1].groupby('tbin',observed=True).agg(n=('ep','size'),drop_rate=('n_drops',lambda s:(s>0).mean())).round(2).to_string())
dc['gbin']=pd.cut(dc.gz_lift,[-10,-1,-0.5,0,0.5,5])
print(dc[dc.lifted==1].groupby('gbin',observed=True).agg(n=('ep','size'),drop_rate=('n_drops',lambda s:(s>0).mean())).round(2).to_string())
print('lateral |gy| at close vs not-clean:')
tmp=pd.concat([ci_tr.assign(env='tr'),ci_tg.assign(env='tg')])
tmp['gybin']=pd.cut(tmp.gy.abs(),[-0.1,0.3,0.6,0.9,1.2,3])
print(tmp.groupby('gybin',observed=True).agg(n=('ep','size'),clean=('clean','mean'),succ=('succ','mean')).round(2).to_string())
```