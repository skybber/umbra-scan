"""Independent four-altitude check; reads raw files only, no umbra_scan imports."""
import json
import numpy as np
import pandas as pd
import erfa
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata

BASE = 'data/raw/'
ALTS = np.array([7000., 11000., 22500., 35793.])
R, RS, AU = 6371., 695700., 149597870.7
NGRID = 30
G = (np.arange(NGRID) + .5)*6/NGRID-3
X,Y = np.meshgrid(G,G)
XF,YF = X.ravel(),Y.ravel()

def unit(ra,dec):
    a,d=np.deg2rad(ra),np.deg2rad(dec)
    return np.stack((np.cos(d)*np.cos(a),np.cos(d)*np.sin(a),np.sin(d)),axis=-1)

def plane(ra,dec,rc,dc):
    a,d,ac,dc=map(np.deg2rad,(ra,dec,rc,dc))
    den=np.sin(d)*np.sin(dc)+np.cos(d)*np.cos(dc)*np.cos(a-ac)
    xi=np.rad2deg(np.cos(d)*np.sin(a-ac)/den)
    eta=np.rad2deg((np.sin(d)*np.cos(dc)-np.cos(d)*np.sin(dc)*np.cos(a-ac))/den)
    return xi,eta

def dirs(ra,dec):
    a,d=np.deg2rad([ra,dec]); c=unit(ra,dec)
    e=np.array([-np.sin(a),np.cos(a),0.]); n=np.array([-np.sin(d)*np.cos(a),-np.sin(d)*np.sin(a),np.cos(d)])
    v=c[None,:]+np.deg2rad(XF)[:,None]*e+np.deg2rad(YF)[:,None]*n
    return v/np.linalg.norm(v,axis=1)[:,None]

def ephemeris(t):
    days=(t-np.datetime64('1950-01-01','ns'))/np.timedelta64(1,'D')
    j1,j2=2433282.5,float(days)
    earth,_=erfa.epv00(j1,j2+31/86400)
    sun=-earth['p']*AU
    xyz=erfa.gd2gc(1,np.deg2rad(-116.865),np.deg2rad(33.3563),1706)/1000
    site=erfa.c2t06a(j1,j2+31/86400,j1,j2,0,0).T@xyz
    return site,sun

def fractions(ra,dec,mid,exp):
    u=dirs(ra,dec); out=np.zeros((len(ALTS),len(u)),np.float32)
    for dt in (np.arange(11)+.5)/11-.5:
        t=np.datetime64(mid,'ns')+np.timedelta64(int(round(dt*exp*60*1e9)),'ns')
        site,sun=ephemeris(t); anti=-sun/np.linalg.norm(sun)
        b=u@site; disc=b*b-(site@site)
        along=u@anti; origin=site@anti
        for k,r in enumerate(R+ALTS):
            loc=site+(-b+np.sqrt(disc+r*r))[:,None]*u
            x=loc@anti; rho=np.linalg.norm(loc-np.outer(x,anti),axis=1)
            dist=np.linalg.norm(sun)
            inner=R-x*(RS-R)/dist; outer=R+x*(RS+R)/dist
            out[k]+=np.where(x>0,np.clip((outer-rho)/(outer-inner),0,1),0)/11
    return out

pl=pd.read_csv(BASE+'hill/plate_times_all.csv').set_index('plate').sort_index()
cat=pd.read_csv(BASE+'vasco/vasco_catalog_v2.0.0.csv')
ctl=pd.read_csv(BASE+'vasco/alina_control_sample_v2.0.0.csv')
cent={}
for name,c in ctl.groupby('Name'):
    v=unit(c.RA.values,c.Dec.values).mean(axis=0)
    cent[name]=(np.rad2deg(np.arctan2(v[1],v[0]))%360,np.rad2deg(np.arctan2(v[2],np.hypot(v[0],v[1]))))

def run(center='archive',clip=1.5,match='sky'):
    clip=float(clip)
    names=pl.index.tolist(); P=len(names); H=len(ALTS); C=NGRID*NGRID
    F=np.empty((P,H,C),np.float32); counts=np.zeros((P,C),np.float32); coords=[]
    for i,name in enumerate(names):
        row=pl.loc[name]; ra,dec=(row.ra_c,row.dec_c) if center=='archive' else cent[name]
        coords.append((ra,dec))
        F[i]=fractions(ra,dec,row.ut,row.exp)
    for i,name in enumerate(names):
        q=cat[cat.Name==name]; ra,dec=coords[i]
        xx,yy=plane(q.RA.values,q.Dec.values,ra,dec)
        good=(np.abs(xx)<=3)&(np.abs(yy)<=3)
        ix=np.clip(((xx[good]+3)*NGRID/6).astype(int),0,NGRID-1)
        iy=np.clip(((yy[good]+3)*NGRID/6).astype(int),0,NGRID-1)
        counts[i]=np.bincount(iy*NGRID+ix,minlength=C)
    touched=F.max(axis=(1,2))>0
    donor=np.where(~touched)[0]; target=np.where(touched)[0]
    n=counts.sum(axis=1)
    q=gaussian_filter(((np.minimum(n[donor],200)/np.maximum(n[donor],1))@counts[donor]).reshape(NGRID,NGRID),1.5,mode='nearest').ravel()
    q/=q.sum()
    f=F[target]; e=f@q; var=(f*f)@q-e*e
    obs=np.einsum('phc,pc->ph',f,counts[target]); exp=n[target,None]*e
    od=np.einsum('phc,dc->phd',f,counts[donor],optimize=True)
    ud=od-n[donor][None,None,:]*e[:,:,None]
    # Null from raw donor plates. Normalize by each shadow shape's donor SD.
    scale=np.std(ud,axis=2,ddof=1).clip(1e-8)
    z=np.clip((obs-exp)/scale,-clip,clip)
    zd=np.clip(ud/scale[:,:,None],-clip,clip)
    weight=np.sqrt(np.maximum(var*n[target,None],0))
    if match=='sky':
        # Coordinate and exposure matching from raw plate metadata.
        lonlat=np.array(coords); v=unit(lonlat[:,0],lonlat[:,1]);
        # Latitude alone avoids fitting candidate counts or the observed deficit.
        cov=np.stack((pl.dec_c.values/40,pl.exp.values/40,(pd.to_datetime(pl.ut).dt.year.values-1953)/4),axis=1)
        distance=((cov[target,None,:]-cov[None,donor,:])**2).sum(axis=2)
        nearest=np.argsort(distance,axis=1)[:,:60]
    else:
        nearest=np.broadcast_to(np.arange(len(donor)),(len(target),len(donor)))
    rng=np.random.default_rng(945102)
    B=20000; draw=nearest[np.arange(len(target))[None,:],rng.integers(nearest.shape[1],size=(B,len(target)))]
    null=np.zeros((B,H)); score=np.zeros(H)
    for p in range(len(target)):
        null+=zd[p,:,draw[:,p]]*weight[p]
        score+=z[p]*weight[p]
    denom=np.sqrt((weight*weight).sum(axis=0)); null/=denom;score/=denom
    local=((null<=score).sum(axis=0)+1)/(B+1)
    # Four-altitude family only; the full 81-altitude p must be >= this p.
    null_p=np.column_stack([rankdata(null[:,h],method='max')/B for h in range(H)])
    min_null=np.min(null_p,axis=1)
    pg=((min_null<=min(local)).sum()+1)/(B+1)
    return dict(center=center,clip=clip,match=match,touched=int(touched.sum()),donors=int((~touched).sum()),
      by_alt=[dict(h=int(ALTS[h]),touched=int((F[:,h]>0).any(1).sum()),observed=float(obs[:,h].sum()),
      expected=float(exp[:,h].sum()),ratio=float(obs[:,h].sum()/exp[:,h].sum()),
      p=float(local[h]),z=float(score[h])) for h in range(H)],global_p_four=float(pg),
      contributors={str(int(ALTS[h])):[(names[target[i]],round(float(obs[i,h]-exp[i,h]),2),round(float(z[i,h]*weight[i,h]),2)) for i in np.argsort(z[:,h]*weight[:,h])[:8]] for h in (0,1)},
      target_names=[names[i] for i in target],N=n[target].astype(int).tolist())

if __name__=='__main__':
    import sys
    out=run(*sys.argv[1:]);print(json.dumps(out,indent=2))
