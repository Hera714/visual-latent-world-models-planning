"""Rebuild seven publication-style figures from the derived CSV exports, CPU only."""
import csv, json, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parents[1]
COLORS=['#2463a5','#b26921','#22826d','#87549e']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':8,
    'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
SOURCES={}

def read(name,folder='data'):
    p=BASE/folder/(name+'.csv')
    SOURCES[str(p.relative_to(BASE)).replace('\\','/')]=hashlib.sha256(p.read_bytes()).hexdigest()
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def save(fig,name,caption):
    fig.text(.01,.005,caption,ha='left',va='bottom',fontsize=8)
    fig.subplots_adjust(bottom=.22,top=.84,wspace=.32)
    for ext in ['png','svg']:fig.savefig(BASE/'figures'/f'{name}.{ext}',dpi=210,bbox_inches='tight')
    plt.close(fig)

def main():
    h=read('prediction_aggregate')
    # Figure 1: independent scales, with native uncertainty from source-group bootstrap.
    fig,axs=plt.subplots(1,2,figsize=(11,4.7))
    for ax,backend,mod in zip(axs,['dino','lewm'],['visual','embedding']):
        for ck,color in zip(['official','trained'],COLORS):
            rr=sorted([r for r in h if (r['backend'],r['checkpoint'],r['mode'],r['modality'])==(backend,ck,'free',mod)],key=lambda r:int(r['horizon_model_steps']))
            x=np.array([int(r['horizon_model_steps']) for r in rr]);y=np.array([float(r['latent_mse_source_equal']) for r in rr])
            ax.plot(x,y,'o-',color=color,label=ck)
            ax.fill_between(x,[float(r['ci95_low']) for r in rr],[float(r['ci95_high']) for r in rr],color=color,alpha=.13)
        ax.set(title=backend.upper()+' / '+mod,xlabel='Forecast model steps',ylabel='Native latent MSE',xticks=[1,3,5,10,20]);ax.legend()
    fig.suptitle('Free Rollout error grows with forecast horizon',y=.98)
    save(fig,'01_free_rollout','W6 cached evidence: 30 correlated windows / 10 source groups; history=3; 5 controls per model step.\nBands: archived source-group bootstrap 95% CI. Separate native scales; no cross-architecture ranking.')
    # Figure 2: teacher denotes a true-history one-step forecast, not H-step accumulation.
    fig,axs=plt.subplots(1,2,figsize=(11,4.7))
    for ax,backend,mod in zip(axs,['dino','lewm'],['visual','embedding']):
        for ck,color in zip(['official','trained'],COLORS):
            for mode,style in [('free','-'),('teacher','--')]:
                rr=sorted([r for r in h if (r['backend'],r['checkpoint'],r['mode'],r['modality'])==(backend,ck,mode,mod)],key=lambda r:int(r['horizon_model_steps']))
                ax.plot([int(r['horizon_model_steps']) for r in rr],[float(r['latent_mse_source_equal']) for r in rr],marker='o',linestyle=style,color=color,label=ck+' / '+('free' if mode=='free' else 'true-history one-step'))
        ax.set(title=backend.upper(),xlabel='Corresponding forecast time (model steps)',ylabel='Native latent MSE',xticks=[1,3,5,10,20]);ax.legend(loc='upper left',fontsize=7);ax.set_ylim(top=ax.get_ylim()[1]*1.32)
    fig.suptitle('Free Rollout versus true-history one-step prediction',y=.98)
    save(fig,'02_teacher_vs_free','W6: 30 correlated windows / 10 source groups. Teacher values at H refer to separate one-step errors at that time.\nTeacher curves are not H-step teacher-forced accumulated errors; native scales differ across architectures.')
    w7=read('translated_layout_evaluation');fig,ax=plt.subplots(figsize=(9,4.8));x=np.arange(3);width=.34
    scores=['model','real_latent_oracle','physical_oracle']
    for i,side in enumerate(['id','ood']):
        rr=[next(r for r in w7 if r['condition']==side and r['score']==s) for s in scores]
        y=np.array([float(r['rate']) for r in rr])*100
        bars=ax.bar(x+(i-.5)*width,y,width,label='Historical '+side.upper(),color=COLORS[i])
        for b,r in zip(bars,rr):ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.3,f"{r['success_count']}/{r['pools']}",ha='center',fontsize=9)
    ax.set(xticks=x,xticklabels=['Model Top-1','Real Latent Oracle','Physical Oracle / coverage'],ylabel='Fixed-bank success (%)',ylim=(0,90));ax.legend()
    ax.set_title('Historical translated-layout candidate selection')
    save(fig,'03_translated_layout','40 ID + 40 translated-layout pools; paired proxy sources; all historical/exploratory.\nThis is not closed-loop OOD planning. Oracle rankings use privileged simulator outcomes.')
    agg=read('ranking_aggregate');fig,ax=plt.subplots(figsize=(9,4.8));scores=['model','real_latent_oracle','physical_oracle'];rr=[]
    for s in scores:rr.append(next(r for r in agg if (r['dataset'],r['condition'],r['score'],r['metric'])==('all','all',s,'top1_success')))
    y=np.array([float(r['estimate']) for r in rr])*100
    bars=ax.bar(range(3),y,facecolor='none',edgecolor='#74a9c5',linewidth=1.0)
    for bar,hatch in zip(bars,['/','.','x']):bar.set_hatch(hatch)
    ax.errorbar(range(3),y,yerr=np.array([[y[i]-100*float(r['ci95_low']) for i,r in enumerate(rr)],[100*float(r['ci95_high'])-y[i] for i,r in enumerate(rr)]]),fmt='none',color='#333333',capsize=4)
    for i,n in enumerate([13,32,42]):ax.text(i,100*float(rr[i]['ci95_high'])+2.0,f'{n}/80',ha='center')
    ax.set(xticks=range(3),xticklabels=['Model Top-1','Real Latent Oracle','Physical Oracle'],ylabel='Success (%)',ylim=(0,75),title='Prediction and goal-metric gaps in the same fixed banks')
    fig.tight_layout(pad=.35)
    for ext in ['png','svg']:
        output=BASE/'figures'/f'04_oracle_ranking.{ext}'
        fig.savefig(output,dpi=210,bbox_inches='tight',pad_inches=.02)
        if ext=='svg':output.write_text('\n'.join(line.rstrip() for line in output.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
    plt.close(fig)
    c=read('candidate_ranking');fig,axs=plt.subplots(1,2,figsize=(11,4.8));buckets=defaultdict(list)
    for r in c:buckets[(r['dataset'],r['case_id'],r['condition'])].append(r)
    for side,color in [('id',COLORS[0]),('ood',COLORS[1])]:
        rr=[r for r in c if r['condition']==side]
        axs[0].scatter([int(r['predicted_rank']) for r in rr],[float(r['physical_cost']) for r in rr],s=7,alpha=.20,color=color,label=side.upper())
    axs[0].axhline(1,color='#333333',ls='--',lw=1,label='Success threshold')
    axs[0].set(xlabel='Within-bank predicted-cost rank (lower is better)',ylabel='Actual physical cost (log)',yscale='log',title='Predicted ranking versus actual outcome');axs[0].legend()
    quant=read('cost_quantile_success')
    usable=[r for r in quant if r.get('dataset')=='all' and r.get('condition')=='all']
    # Derive quartiles from candidate CSV if archived quantile schema changes.
    rates=[]
    for q in range(4):
        vals=[]
        for rows in buckets.values():
            sorted_rows=sorted(rows,key=lambda r:(float(r['predicted_total']),int(r['candidate_index'])))
            vals.extend(r['physical_success'].lower()=='true' for r in sorted_rows[q*8:(q+1)*8])
        rates.append(float(np.mean(vals)))
    axs[1].bar(range(4),np.array(rates)*100,color=COLORS[0]);axs[1].set(xticks=range(4),xticklabels=['Lowest cost','Q2','Q3','Highest cost'],ylabel='Candidate success (%)',title='Within-bank cost quartiles')
    fig.suptitle('Candidate predicted cost does not perfectly order physical success',y=.98)
    save(fig,'05_predicted_vs_physical','2,560 dependent candidates in 80 historical banks (32 each). Quartiles: eight candidates per bank per bin.\nScatter uses within-bank cost rank to avoid pooling goal-dependent cost scales; no candidate-level independence claim.')
    t=read('TABLE_4_method_ablation','tables');fig,axs=plt.subplots(1,3,figsize=(13,4.8));methods=['original','combo_action_planner','combo_objective_planner'];labels=['Original','Smoothness','Progress'];x=np.arange(3)
    for phase,color,offset in [('development',COLORS[0],-.18),('independent',COLORS[1],.18)]:
        rr=[next(r for r in t if r['original_stage']==phase and r['method_id']==m) for m in methods]
        for ax,key,title in zip(axs,['success_rate','block_position_error_px','block_angle_error_rad'],['Success (%)','Block position error (px)','Periodic angle error (rad)']):
            values=[float(r[key])*(100 if key=='success_rate' else 1) for r in rr]
            bars=ax.bar(x+offset,values,.36,color=color,label='Development' if phase=='development' else 'Viewed seed-held-out')
            if key=='success_rate':
                for b,r in zip(bars,rr):ax.text(b.get_x()+b.get_width()/2,b.get_height()+.4,f"{r['successes']}/{r['n']}",ha='center',fontsize=8)
            ax.set(xticks=x,xticklabels=labels,title=title);ax.tick_params(axis='x',labelrotation=15)
    axs[0].set_ylim(0,30);axs[0].legend(loc='upper right');fig.suptitle('Stage C: auxiliary changes did not improve held-out success',y=.98)
    save(fig,'06_planning_method_ablation','16 development tasks / method; 16 viewed seed-held-out tasks / evaluated method. Frozen cov100; 25 controls once.\nDevelopment selected methods; no fresh independent confirmation. Position/angle gains cannot replace task success.')
    pr=read('probe_selected_head');fig,axs=plt.subplots(1,2,figsize=(10,4.8));labels=['Train (48)','Validation (8)','Internal test (8)']
    for ax,key,threshold,title in zip(axs,['joint_position_error_px','block_angle_error_deg'],[10,10],['Joint position error (px)','Periodic angle error (degrees)']):
        rr=[next(r for r in pr if r['split']==s) for s in ['train','validation','internal_test']]
        vals=[float(r[key]) for r in rr];ax.bar(range(3),vals,color=COLORS[:3]);ax.axhline(threshold,color='#333333',ls='--',label='Mean acceptance threshold')
        for i,v in enumerate(vals):ax.text(i,v+max(vals)*.025,f'{v:.2f}',ha='center',fontsize=9)
        ax.set(xticks=range(3),xticklabels=labels,title=title,ylim=(0,max(vals)*1.24));ax.legend(fontsize=8,loc='upper left')
    fig.suptitle('Physical Probe: fit does not transfer reliably',y=.98)
    save(fig,'07_probe_generalization','SpatialConv chosen by validation only; 48/8/8 source episodes; 432/72/72 frames; internal test now viewed.\nBoth validation and test gates failed. These are Probe decoding errors, not physical dynamics prediction errors.')
    (BASE/'reports/FIGURE_SOURCES.json').write_text(json.dumps(dict(csv_sha256=SOURCES,figures=7,new_model_calls=0,new_simulator_calls=0),indent=2)+'\n',encoding='utf-8')
    print('Built seven PNG + SVG figures from derived CSV evidence.')

if __name__=='__main__':main()
