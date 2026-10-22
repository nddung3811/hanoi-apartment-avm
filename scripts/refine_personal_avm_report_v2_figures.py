from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,NullFormatter
r=Path('report');d=r/'data/personal_final_v2';f=r/'figures/personal_final_v2'
# Correct prose to the exact stored 100%-same-project subgroup statistic.
for p in [r/'chapters/ch08_error.tex',Path('scripts/revise_personal_avm_report_v2.py')]:
 s=p.read_text(encoding='utf8').replace('khoảng -0,007 điểm','khoảng -0,021 điểm');p.write_text(s,encoding='utf8')
# Redraw from plot-ready data, not models or changed statistical definitions.
x=pd.read_csv(d/'unit_conditioned.csv');m=pd.read_csv(d/'area_conditional_bins.csv');fig,aa=plt.subplots(2,2,figsize=(9,6))
aa[0,0].scatter(x.area_m2,x.reference_residual_log,s=3,alpha=.1);aa[0,0].plot(m.area,m.residual,'o-',color='#a43c35');aa[0,0].set_xscale('log');aa[0,0].xaxis.set_major_locator(FixedLocator([30,50,80,120,200,400]));aa[0,0].set_xticklabels(['30','50','80','120','200','400']);aa[0,0].xaxis.set_minor_formatter(NullFormatter());aa[0,0].set_xlabel('Diện tích (m², log)');aa[0,0].set_ylabel('Chênh log đơn giá')
for ax,c,label in [(aa[0,1],'bedrooms','Phòng ngủ'),(aa[1,0],'bathrooms','Phòng tắm')]:
 groups=[(k,g) for k,g in x.dropna(subset=[c]).groupby(c) if len(g)>=30];ax.boxplot([g.reference_residual_log for k,g in groups],tick_labels=[f'{k:g}\nN={len(g):,}'.replace(',','.') for k,g in groups],showfliers=False);ax.set_xlabel(label);ax.set_ylabel('Chênh log đơn giá')
aa[1,1].axis('off');aa[1,1].text(.02,.9,'N = 7.208 bản ghi có tham chiếu dự án\n\nChênh log đơn giá =\nlog(đơn giá căn) − log(tham chiếu OOF)\n\nKhông dùng trung vị dự án tính toàn tập.\nLiên hệ quan sát, không phải nhân quả.',va='top',fontsize=10)
for ax in aa.flat[:3]:ax.axhline(0,color='grey',lw=.7)
fig.tight_layout();fig.savefig(f/'unit_conditioned.png',dpi=190,bbox_inches='tight');plt.close(fig)
x=pd.read_csv(d/'missingness_city.csv');fig,ax=plt.subplots(figsize=(9,4.8));fields=['bedrooms','bathrooms','distance_primary_center_m','project_id'];vals=x[[c+'_missing_percent' for c in fields]].to_numpy();im=ax.imshow(vals,aspect='auto',cmap='Blues');ax.set_xticks(range(4),['Phòng ngủ','Phòng tắm','GEO','Dự án']);vn={'Hanoi':'Hà Nội','Binh Duong':'Bình Dương','Da Nang':'Đà Nẵng','Ho Chi Minh City':'TP. Hồ Chí Minh','Hung Yen':'Hưng Yên','Khanh Hoa':'Khánh Hòa','Hai Phong':'Hải Phòng','Ba Ria Vung Tau':'Bà Rịa–Vũng Tàu','Quang Ninh':'Quảng Ninh','Dong Nai':'Đồng Nai','Ha Nam':'Hà Nam','Long An':'Long An','Binh Dinh':'Bình Định'}
ax.set_yticks(range(len(x)),[f'{vn.get(k,k)}; N={n:,}'.replace(',','.') for k,n in zip(x.group,x.N)],fontsize=9)
for i in range(len(x)):
 for j in range(4):ax.text(j,i,f'{vals[i,j]:.1f}'.replace('.',','),ha='center',va='center',color='white' if vals[i,j]>vals.max()*.5 else 'black',fontsize=8)
fig.colorbar(im,ax=ax,label='Tỷ lệ thiếu đầu vào (%)');fig.tight_layout();fig.savefig(f/'missingness_city.png',dpi=190,bbox_inches='tight');plt.close(fig)
# Reorder only display of share groups; retain exact bins/statistics in CSV.
p=r/'tables/personal_final_v2/comparable_delta.tex';s=p.read_text(encoding='utf8');lines=s.splitlines();rows=[z for z in lines if z.startswith('Cùng dự án ')];rank={'Cùng dự án 0':0,'Cùng dự án >0':1,'Cùng dự án 50':2,'Cùng dự án 100':3};ordered=sorted(rows,key=lambda z:next(i for k,i in rank.items() if z.startswith(k)))
pos=[i for i,z in enumerate(lines) if z.startswith('Cùng dự án ')]
for i,z in zip(pos,ordered):lines[i]=z
p.write_text('\n'.join(lines)+'\n',encoding='utf8')
# Fix plotting defaults for any future lightweight report generation too.
p=Path('scripts/analyze_personal_avm_report_v2.py');s=p.read_text(encoding='utf8').replace("from matplotlib.patches", "from matplotlib.patches")
s=s.replace("cn={'Hanoi'","cn={'Dong Nai':'Đồng Nai','Ha Nam':'Hà Nam','Binh Dinh':'Bình Định','Quang Ninh':'Quảng Ninh','Long An':'Long An','Hanoi'")
p.write_text(s,encoding='utf8')
print('Figure ticks/city labels and same-project statistic corrected without changing analysis bins.')
