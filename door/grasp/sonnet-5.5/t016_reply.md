HYPOTHESIS: unchanged (the weaker closing and slip story still stands): the slip is a gradual finger-1 drift to its limit, not a single-step jump, so my jump threshold found nothing.

The query failed because the slip is gradual, not a single-step jump of more than 0.004. I'll anchor on the first step after the handle turns past 1.0 where q1 exceeds 0.0385 (these anchor times were already computed as S_tg[:,2]) and zoom a 24-step window around it.

```python
for i in [0,3]:
    t=S_tg[i,2]
    print("== target ep",i,"slip t=",t)
    zoom(O_tg,A_tg,i,t-14,t+6)
```