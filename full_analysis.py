import pandas as pd, numpy as np
from scipy import stats
U=''  # folder holding the price CSV
df=pd.read_csv(U+'Karachi_100_cleaned.csv')
d=pd.to_datetime(df.Date,format='%m/%d/%Y'); px=pd.to_numeric(df.Price.astype(str).str.replace(',',''))
assert d.is_monotonic_increasing
R=np.log(px/px.shift()).values; D=d.values; N=len(R)
def on_after(x): return int(np.searchsorted(D,np.datetime64(x)))
def estwin(i,mask):
    out=[];j=i-2
    while len(out)<150 and j>=1:
        if not mask[j]: out.append(j)
        j-=1
    assert len(out)==150; return out
def masks(idx):
    m=np.zeros(N,bool)
    for i in idx: m[i-1:i+2]=True
    return m
def rec(i,mu,band):
    cum=np.cumsum(R[i-1:min(i+61,N)]-mu); n=len(cum)-2  # last T available
    for T in range(1,61):
        if T+2>=len(cum): return (60,0) if i+61<=N else (T-1,0)
        if abs(cum[T+1])<=band and abs(cum[T+2])<=band: return (T,1)
    return (60,0)
# new list
ev=[]
def add(ids,typ,ep,dates):
    for i,x in zip(ids,dates): ev.append(dict(id=i,type=typ,ev=x))
def nxt(x): return int(np.searchsorted(D,np.datetime64(x),side='right'))
F='2015-02-27 2018-06-29 2018-10-19 2019-02-22 2019-06-21 2019-10-18 2020-02-21 2020-06-24 2020-10-23 2021-02-25 2021-06-25 2021-10-21 2022-03-04 2022-06-17 2022-10-21'.split()
I='2015-03-27 2015-06-26 2015-09-28 2015-12-18 2016-03-25 2016-06-27 2016-09-28 2019-07-03 2019-12-19 2020-04-16 2021-03-24 2022-02-02 2022-08-29 2023-07-12 2024-01-11 2024-04-29 2024-09-25 2025-05-09 2025-12-08'.split()
for k,x in enumerate(F):
    ev.append(dict(id=f'F{k+1:02d}',ep=f'F{k+1:02d}',type='FATF',date=x,i=nxt(x)))
for k,x in enumerate(I): ev.append(dict(id=f'I{k+1:02d}',ep=f'I{k+1:02d}',type='IMF',date=x,i=nxt(x)))
# id, episode, date, first date the market could respond
for e,p,x,z in [('E01','E01','2017-07-28','2017-07-28'),('E02','E01','2017-08-01','2017-08-01'),('E03','E03','2018-06-01','2018-06-01'),('E04','E04','2018-07-25','2018-07-26'),('E05','E05','2018-08-17','2018-08-18'),('E06','E05','2018-08-18','2018-08-18'),('E08','E08','2022-04-10','2022-04-11'),('E09','E08','2022-04-11','2022-04-11'),('E10','E10','2023-08-14','2023-08-15'),('E11','E11','2024-02-08','2024-02-09'),('E12','E12','2024-03-03','2024-03-04'),('E13','E12','2024-03-04','2024-03-04')]:
    ev.append(dict(id=e,ep=p,type='Elections/PM',date=x,i=on_after(z)))
for e,p,x in [('M01','M01','2016-09-29'),('M02','M02','2019-02-26'),('M03','M02','2019-02-27'),('M04','M04','2025-05-07'),('M05','M04','2025-05-10')]:
    ev.append(dict(id=e,ep=p,type='Military',date=x,i=on_after(x)))
assert len(ev)==51
mask=masks([e['i'] for e in ev])
eps={}
for e in ev: eps.setdefault(e['ep'],e)
E=pd.DataFrame(eps.values()).reset_index(drop=True); assert len(E)==45
for k,i in enumerate(E.i):
    w=estwin(i,mask); mu=R[w].mean(); sd=R[w].std(ddof=1)
    E.loc[k,'mu']=mu;E.loc[k,'sd']=sd;E.loc[k,'car']=(R[i-1:i+2]-mu).sum()*100
    E.loc[k,'T'],E.loc[k,'e']=rec(i,mu,.005)
E['day0']=d.iloc[E.i].dt.strftime('%d %b %Y').values
def w3(i): return {i-1,i,i+1}
E['overlap']=[any((o['type']!=r.type) and w3(o['i'])&set().union(*[w3(a['i']) for a in ev if a['ep']==r.ep]) for o in ev) for r in E.itertuples()]
types=['FATF','IMF']; names=['FATF','IMF','Elections/PM','Military']
def logrank(T1,e1,T2,e2):
    T=np.r_[T1,T2];e=np.r_[e1,e2];a=np.r_[np.ones(len(T1)),np.zeros(len(T2))]==1
    O=X=V=0
    for t in np.unique(T[e==1]):
        risk=T>=t;n=risk.sum();n1=(risk&a).sum();dd=((T==t)&(e==1)).sum()
        O+=((T==t)&(e==1)&a).sum();X+=dd*n1/n
        V+=dd*(n-dd)/(n-1)*n1/n*(1-n1/n)
    c=(O-X)**2/V;return c,stats.chi2.sf(c,1)
def tests(Q):
    a,b=Q[Q.type=='FATF'],Q[Q.type=='IMF'];x,y=a.car.values,b.car.values
    z=np.r_[x,y];rng=np.random.default_rng(1);o=abs(x.mean()-y.mean());k=0
    for _ in range(20000):
        q=rng.permutation(z);k+=abs(q[:len(x)].mean()-q[len(x):].mean())>=o-1e-12
    mw=stats.mannwhitneyu(x,y);we=stats.ttest_ind(x,y,equal_var=False);ab=stats.mannwhitneyu(abs(x),abs(y))
    return dict(n=(len(x),len(y)),mean=(x.mean(),y.mean()),U=mw.statistic,p=mw.pvalue,t=we.statistic,pw=we.pvalue,perm=(k+1)/20001,abs=ab.pvalue,lr=logrank(a['T'].values,a.e.values,b['T'].values,b.e.values))
ALL=tests(E); NO=tests(E[~E.overlap])
print(E[['id','type','day0','car','T','e','overlap']].to_string())
print(ALL);print(NO)
for n in names:
    z=E[E.type==n];q=z[~z.overlap]
    print(n,len(z),z.car.mean(),z.car.median(),z.car.std(),z.car.abs().median(),int(z.e.sum()),'| no overlap',len(q),q.car.mean() if len(q) else None,[int(((z.e==1)&(z['T']<=k)).sum()) for k in (5,10,20,30,60)])
for n in types:
    z=E[E.type==n];print(n,'t',stats.ttest_1samp(z.car,0).pvalue,'W',stats.wilcoxon(z.car).pvalue)
BANDS=[]
for name,band in [('±0.25%',lambda s:.0025),('±0.5% (main)',lambda s:.005),('±1.0%',lambda s:.01),('0.5 × daily σ',lambda s:.5*s),('1 × daily σ',lambda s:s),('1.5 × daily σ',lambda s:1.5*s)]:
    q=[rec(r.i,r.mu,band(r.sd)) for r in E.itertuples()]
    Q=E.assign(T=[a for a,_ in q],e=[b for _,b in q]);a,b,c,m=[Q[Q.type==t] for t in names]
    p=logrank(a['T'].values,a.e.values,b['T'].values,b.e.values)[1]
    BANDS.append([name]+[int(z.e.sum()) for z in (a,b,c,m)]+[f'{p:.3f}'.lstrip('0')]);print(BANDS[-1])
ok=[i for i in range(152,N-61) if not mask[i-1:i+61].any() and (~mask[1:i-1]).sum()>=150]
pre={i:rec(i,R[estwin(i,mask)].mean(),.005)[1] for i in ok};rng=np.random.default_rng(1)
res=[np.mean([pre[i] for i in rng.choice(ok,44,replace=False)]) for _ in range(300)]
print('placebo',len(ok),np.mean(res),np.percentile(res,[2.5,97.5]),E.e.sum())
E.to_csv('event_results_v1_2.csv',index=False)

# ===== Readable summary of all tests =====
print('\n===== SUMMARY =====')
print(len(ev),'events,',len(E),'episodes')
for lab,z in [('All episodes',ALL),('Flagged overlaps removed',NO)]:
    print(f"\n{lab}: FATF n={z['n'][0]}, IMF n={z['n'][1]}")
    print(f"  Mean CAR %: FATF {z['mean'][0]:.2f}, IMF {z['mean'][1]:.2f}")
    print(f"  Mann-Whitney p={z['p']:.3f} | Welch p={z['pw']:.3f} | Permutation p={z['perm']:.3f} | Absolute CAR p={z['abs']:.3f}")
    print(f"  Log-rank recovery p={z['lr'][1]:.3f}")
print('\nDifference from zero (Holm = adjusted for the two types)')
for name,fn in [('t-test',lambda x:stats.ttest_1samp(x,0).pvalue),('Wilcoxon',lambda x:stats.wilcoxon(x).pvalue)]:
    p={t:fn(E[E.type==t].car) for t in types}
    lo,hi=sorted(p,key=p.get); h={lo:min(1,2*p[lo])}; h[hi]=min(1,max(h[lo],p[hi]))
    for t in types: print(f"  {t} {name}: p={p[t]:.3f}, Holm p={h[t]:.3f}")

import matplotlib.pyplot as plt

# Figure 4.1: average cumulative abnormal return by event type
plt.figure(figsize=(7,4))
for n in ['FATF','IMF','Elections/PM','Military']:
    z=E[E.type==n]
    path=np.mean([np.cumsum(R[r.i-1:r.i+61]-r.mu)*100 for r in z.itertuples() if r.i+61<=N],axis=0)
    plt.plot(range(-1,61),path,label=f'{n} (n={len(z)})',ls='--' if n=='Military' else '-')
plt.axhline(0,c='grey',lw=.6)
plt.xlabel('Trading day'); plt.ylabel('Mean CAR (%)'); plt.legend(); plt.tight_layout()
plt.savefig('Figure_4_1_CAR_by_type.png',dpi=200); plt.show()

# Figure 4.2: Kaplan-Meier recovery curves (all censoring is at day 60)
plt.figure(figsize=(7,4))
for n in ['FATF','IMF']:
    z=E[E.type==n]; x=range(61)
    plt.step(x,[1-((z.e==1)&(z['T']<=k)).mean() for k in x],where='post',label=n)
plt.ylim(0,1.02)
plt.xlabel('Trading days'); plt.ylabel('Share not yet recovered'); plt.legend(); plt.tight_layout()
plt.savefig('Figure_4_2_recovery_curves.png',dpi=200); plt.show()
