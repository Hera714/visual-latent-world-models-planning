"""Stage C fixed grids and staged selection. Written before any Stage C scores."""
from copy import deepcopy
CHECKPOINT_SHA256='17194fe5a911112ecdac4ce236441204eff9263f1914db3c7c42bf52e2b22c67'
BASE={'planner':'cem','representation':'full','samples':300,'elites':30,'iterations':30,'var_scale':1.0,'bounds':None}
OBJECTIVE={'visual_weight':1.,'proprio_weight':1.,'normalize':False,'temporal':'terminal','patch':'global','smooth_weight':0.}

def variant(name,family,objective=None,search=None):
 return {'name':name,'family':family,'objective':{**OBJECTIVE,**(objective or {})},'search':{**BASE,**(search or {})}}

def screening_grid():
 rows=[variant('original','baseline'),variant('rate_matched','control',search={'representation':'hold'})]
 rows += [variant('visual_only','objective',{'proprio_weight':0}),variant('proprio_only','objective',{'visual_weight':0}),variant('modality_normalized','objective',{'normalize':True})]
 rows += [variant('proprio_weight_'+str(w).replace('.','p'),'objective',{'proprio_weight':w}) for w in (.25,4.)]
 rows += [variant('temporal_'+t,'objective',{'temporal':t}) for t in ('discounted','mean','progress')]
 rows += [variant('patch_'+t,'objective',{'patch':t}) for t in ('spatial','foreground','object')]
 rows += [variant('spline_'+t,'action',search={'representation':t,'knots':5}) for t in ('linear','cubic')]
 rows += [variant('ar1_'+str(r).replace('.','p'),'action',search={'rho':r}) for r in (.5,.9)]
 rows += [variant('mean_smoothing','action',search={'mean_smoothing':.25}),variant('momentum','action',search={'momentum':.25}),variant('variance_floor','action',search={'variance_floor':.1}),variant('entropy_reset','action',search={'entropy_reset':True})]
 rows += [variant('smooth_'+str(w).replace('.','p'),'action',{'smooth_weight':w}) for w in (.01,.1)]
 rows += [variant('mppi_'+str(t).replace('.','p'),'planner',search={'planner':'mppi','temperature':t}) for t in (.2,1.)]
 rows += [variant('gradient_'+str(lr).replace('.','p'),'planner',search={'planner':'gradient','restarts':8,'gradient_steps':60,'lr':lr}) for lr in (.03,.1)]
 # D reuses the baseline solution as a CEM-screened incumbent, explores a fixed
 # 300-action local candidate bank and reranks its top8, no baseline CEM rerun.
 rows += [variant('robust_'+r,'robust',search={'robust_ranking':r,'local_candidates':300,'local_sigma':.15,'robust_topk':8,'perturbations':5,'perturb_sigma':.05,'beta':1.}) for r in ('original','mean','mean_std')]
 return rows

PROTOCOL={
 'version':'stage_c_v1','checkpoint_sha256':CHECKPOINT_SHA256,
 'screen_cases':'first four distinct-source entries in frozen W10J selection, unchanged order, not outcome-selected',
 'all_dev_cases':16,'historical_data_status':'exploratory_development_not_final_test',
 'action_horizon_controls':25,'frameskip':5,'model_horizon':5,'n_taken_actions':5,
 'success':'joint 4D agent/block position L2 <20 px AND circular angle error <pi/9',
 'sampling_budget':'300x30 trajectories x5 predictor steps; final diagnostics reported separately',
 'gradient_budget':'8 restarts x60 Adam steps; measured forward/backward candidate-steps and time, not assumed equivalent to sampling calls',
 'hard_action_bounds':None,'hard_bound_note':'original relative controls are not clipped; retain same unconstrained action domain for every optimizer; saturation is null, report max magnitude',
 'scales':'mean squared difference of pairs of original training observations 5 control steps apart, using only 12 previously fixed train sources, no val/test',
 'random_seed':'same recorded per-task planner seed for all methods; independent robust perturbation seed=planner_seed+17',
 'selection_order':['higher success count','lower mean block position L2','lower mean periodic block angle','lower mean agent position L2','lower measured planning seconds','lexicographic method name'],
 'combination_rules':'best objective/action/alternative-planner in each family by fixed order, test O+A, O+P, A+P, O+A+P; only noninferior primary success and strictly better secondary rank modules called effective; no grid Cartesian product; duplicate configs reuse',
 'dev_finalists':3,'dev_selection':'top3 distinct nonbaseline configurations from screening/combination by same order; no refitting parameters',
 'independent_cases':16,'independent_seed_start':41000000,'independent_max_attempts':256,
 'independent_task_generation':'new-seed matched PushTWrapper contact-push reference trajectories, geometric acceptance before any model score; goal is actual frame25, no reference actions supplied to planning; only seed-held-out same-simulator assessment, not novel-domain generalization',
 'independent_filter':'finite states and RGB; joint first4 displacement>=25px, block translation>=15px OR circular angle>=pi/18; reject purely by geometric/task validity, never planner outcomes',
 'method_freeze':'choose up to2 finalists using16-development results, save method/config/code hashes BEFORE independent outcome evaluation; one look only',
 'robust_scope':'local reranking around stored original CEM incumbent, not calibrated epistemic uncertainty; nominal/perturb-mean/mean+std share bank and perturbations; extra budget explicitly reported',
 'probe_data':{'seeds_start':31000000,'episodes':64,'train':48,'validation':8,'internal_test':8,'controls_per_episode':40,'encode_stride':5},
 'probe_acceptance':{'mean_joint_l2_max_px':10,'mean_angle_max_deg':10,'each_episode_joint_l2_max_px':15,'each_episode_angle_max_deg':15,'p90_joint_l2_max_px':20,'p90_angle_max_deg':20,'must_beat_mean_baseline':True,'selection':'validation only, then selected head evaluated once on8 internal test episodes; both splits must pass'},
 'physical_if_accepted':{'lambda':[.25,1.],'physical_angle_scale_rad':.3490658503988659,'position_scale_px':20,'comparisons':['latent_only','physical_only','latent_plus_physical']},
 'statistics':'paired episode bootstrap10000 seed20261208; report win/loss/tie and uncertainty, frame samples not independent; selection optimism explicit',
 'final_outputs':['METHOD_SCREENING_RESULTS.csv','METHOD_COMBINATION_RESULTS.csv','FINAL_COMPARISON.csv','METHOD_IMPROVEMENT_REPORT.md'],
 'resume':'atomic individual JSON, verify task/config/checkpoint hashes, skip completed; single checkpoint GPU queue; no global final-test-driven retuning'
}
