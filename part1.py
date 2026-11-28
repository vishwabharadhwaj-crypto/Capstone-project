import os, numpy as np
from common import load,save_txt
os.makedirs('outputs',exist_ok=True); names,a=load(); y=a[:,9]; x=a[:,4]; n=len(y)
mean=y.mean(); sd=y.std(ddof=1); se=sd/np.sqrt(n); z=(mean-8)/se
r={'n':n,'mean_value':mean,'sd_value':sd,'se_value':se,'ci_lower':mean-1.96*se,'ci_upper':mean+1.96*se,'z_stat':z,'reject_h0':abs(z)>1.96,'n_required':int(np.ceil((1.96*sd/.5)**2))}
xc=x-x.mean(); reg_slope=np.sum(xc*(y-y.mean()))/np.sum(xc**2); reg_intercept=y.mean()-reg_slope*x.mean();fit=reg_intercept+reg_slope*x
TSS=np.sum((y-y.mean())**2);ESS=np.sum((fit-y.mean())**2);RSS=np.sum((y-fit)**2)
r.update(reg_slope=reg_slope,reg_intercept=reg_intercept,tss=TSS,ess=ESS,rss=RSS,tss_equals_ess_plus_rss=abs(TSS-ESS-RSS)<1e-6*TSS,r2=1-RSS/TSS,rmse=np.sqrt(RSS/n),mae=np.mean(abs(y-fit)))
zx=xc/x.std(ddof=1);m=c=0.; costs={0:np.mean(y*y)}
for i in range(1,501):
 e=m*zx+c-y;m-=.1*2*np.mean(zx*e);c-=.1*2*np.mean(e)
 if i in (1,10,100,500):costs[i]=np.mean((m*zx+c-y)**2)
r.update(gd_J0=costs[0],gd_J1=costs[1],gd_J10=costs[10],gd_J100=costs[100],gd_J500=costs[500],gd_slope=m/x.std(ddof=1),gd_intercept=c-m*x.mean()/x.std(ddof=1),gd_slope_gap=abs(m/x.std(ddof=1)-reg_slope))
order=np.argsort(fit,kind='stable'); resid=y-fit
r['resid_sd_lower_raw']=resid[order[:400]].std(ddof=1);r['resid_sd_upper_raw']=resid[order[400:]].std(ddof=1);r['resid_sd_ratio_raw']=r['resid_sd_upper_raw']/r['resid_sd_lower_raw']
lx=np.log(x);ly=np.log(y); lxc=lx-lx.mean(); ls=np.sum(lxc*(ly-ly.mean()))/np.sum(lxc*lxc);li=ly.mean()-ls*lx.mean();lf=li+ls*lx;lr=ly-lf;lt=np.sum((ly-ly.mean())**2);lss=np.sum((lf-ly.mean())**2);lrs=np.sum(lr**2)
r.update(loglog_intercept=li,loglog_slope=ls,loglog_r2=1-lrs/lt,loglog_rmse=np.sqrt(lrs/n));lo=np.argsort(lf,kind='stable');r['resid_sd_lower_log']=lr[lo[:400]].std(ddof=1);r['resid_sd_upper_log']=lr[lo[400:]].std(ddof=1);r['resid_sd_ratio_log']=r['resid_sd_upper_log']/r['resid_sd_lower_log']
X=np.column_stack([np.ones(n),lx,a[:,1:4],a[:,5:9]]);beta=np.linalg.solve(X.T@X,X.T@ly);pred=X@beta;rss=np.sum((ly-pred)**2);r2=1-rss/lt;r.update({f'mr_beta_{i}':v for i,v in enumerate(beta)});r['mr_r2']=r2;r['mr_adj_r2']=1-(1-r2)*(n-1)/(n-7-1);r['loglog_adj_r2']=1-(1-r['loglog_r2'])*(n-1)/(n-1-1-1)
save_txt('outputs/part1_results.txt',r)
