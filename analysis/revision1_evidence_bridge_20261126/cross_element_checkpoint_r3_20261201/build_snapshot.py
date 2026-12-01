#!/usr/bin/env python3
"""Build compact R3 metadata only; never opens large model/checkpoint/dataset payloads."""
import csv, hashlib, json, pathlib, sqlite3

ROOT = pathlib.Path(__file__).resolve().parent
DB = ROOT / 'cross_element_campaign_r3.sqlite'
SCHEMA = (ROOT / 'schema.sql').read_text()
ARCHIVE = '/scratch16/pclancy3/yi/MigrationBench_data_archive/campaigns/cross_element_generalization_20261004'
DATA = '/scratch16/pclancy3/yi/revision1_migrationbench_runs/multit_grouped_A2_20261001/data_grouped_multiT'
FOUNDATION = '/data/pclancy3/yi/flare-data/1-Cr-Sb2Te3/3.fine-tuning/2-layer/X-FORCE/xforce/models/Foundation-MACE-matpes-pbe-omat-ft.model'
SEEDS = {
  123: dict(root='cross_element_generalization_final_20261004', job='31584299', parent=None, task=None, host='gpu04',
    run='broad_roster_ft_seed123_final_epoch', timestamp='2026-10-04',
    log='broad_roster_ft_seed123_final_epoch_run-123.log', logsha='97580459c22452e7710b8ff50a2db36449398fd959c272d6122b026caa83854c',
    checkpoint=('broad_roster_ft_seed123_final_epoch_run-123_epoch-999.pt',296805083,'d40589f874ffc0a38fea6886d6fdd15149e10cf29a89a8ef820e5e3a3a29328f'),
    alias=('broad_roster_ft_seed123_final_epoch.model',79472817,'f4e280e7d7fd36921f84a911575245911f74dccf354c94e13cb3c9bf62101d7c','2026-10-04 20:35:44.011463 -0400'),
    runmodel=('broad_roster_ft_seed123_final_epoch_run-123.model',79473617,'49d9cf7eb20f306e4ef90a5b9651eab9e4695995a5f677ec52428f01be3c0f30','2026-10-04 20:35:43.806607 +0000'),
    compiled=('broad_roster_ft_seed123_final_epoch_compiled.model',79569437,'cec848d64183e56ac46f505bb86e5fd1153c20f203209d3f0e2f0f2909b03f72','2026-10-04 20:35:44.011463 -0400'),
    train=(2.4,12.6,2.67), valid=(11.3,203.6,42.45), test=(27.8,492.5,93.38)),
  456: dict(root='cross_element_generalization_seeds_20261004', job='31585681', parent='31585322', task=456, host='gpu07',
    run='broad_roster_ft_seed456_final_epoch', timestamp='2026-10-04',
    log='broad_roster_ft_seed456_final_epoch_run-456.log', logsha='c8d95dbff5428a8d6c8bf6978a814ff7f1450e5d75144e318d4b2056d7e3c4fe',
    checkpoint=('broad_roster_ft_seed456_final_epoch_run-456_epoch-999.pt',296805083,'5d042268cb340f5248f193dd426a5ea6c5e7455a42b61b7a4514096767856c10'),
    alias=('broad_roster_ft_seed456_final_epoch.model',79472817,'a4193dc8049fa3f19d187cb6b8332710a992e1cc4d755568d27d6f48215ccc3c','2026-10-04 20:40:23.047336 -0400'),
    runmodel=('broad_roster_ft_seed456_final_epoch_run-456.model',79473617,'e12494ad83528e84cf27d8e428573e4f1210c38e7846c5451aadd9ebb3958f74','2026-10-05 00:40:22.852459 +0000'),
    compiled=('broad_roster_ft_seed456_final_epoch_compiled.model',79569437,'f7c1782043ec17092a95e0c58e7abe3e9298140ae77d1fd0571145139e60b0ac','2026-10-04 20:40:23.047336 -0400'),
    train=(2.4,13.0,2.76), valid=(12.2,208.8,43.52), test=(25.8,310.8,58.93)),
  789: dict(root='cross_element_generalization_seeds_20261004', job='31585322', parent='31585322', task=789, host='gpu08',
    run='broad_roster_ft_seed789_final_epoch', timestamp='2026-10-04',
    log='broad_roster_ft_seed789_final_epoch_run-789.log', logsha='738f4ba9e70f0dab293bdd86f84a79c8849dfd591ce069635991ac77de6ab4e3',
    checkpoint=('broad_roster_ft_seed789_final_epoch_run-789_epoch-999.pt',296805083,'f652380ec6119a6434478d41ea04df50f61e64e8f0e4a948b76e87e360b45fcf'),
    alias=('broad_roster_ft_seed789_final_epoch.model',79472817,'ad6a4d416d051619c68f3be7f148725af421337703e6752643e47f44b91e659f','2026-10-04 20:38:09.283893 -0400'),
    runmodel=('broad_roster_ft_seed789_final_epoch_run-789.model',79473617,'8635713a42ff113e4bb9e329e903db223ac2291e60a46b6172684dcac83d2278','2026-10-05 00:38:09.055049 +0000'),
    compiled=('broad_roster_ft_seed789_final_epoch_compiled.model',79569437,'dbe6147d73d9e342c25ff6266e652bebfd842fd431c26436242a69ec576fda18','2026-10-04 20:38:09.283893 -0400'),
    train=(2.5,11.5,2.45), valid=(12.6,222.0,46.28), test=(31.8,1069.7,202.79)),
}
INPUTS = [
 ('dataset_train','train_dataset',f'{DATA}/train.xyz',24950117,'b240052d557fb27b41af6fb31ad80b25261d96f9667050ca83fcbdb922694f9b'),
 ('dataset_valid','valid_dataset',f'{DATA}/valid.xyz',3153851,'44d2877ccd9d4ddbf3c470d7a6c5f2b794802a9b03444d211b89237df99dd117'),
 ('dataset_test','test_dataset',f'{DATA}/test.xyz',7341974,'5adcf16c7220eae90bd2d9a9f792e2dce281e1300bdbb86054ef94e255188648'),
 ('foundation_model','foundation_model',FOUNDATION,79471284,'e618ad582b84239905b9c3b77ce6e9ce111b0ecd1533223a1a6aac7a696b8aa0')]

def build():
 if DB.exists(): DB.unlink()
 c=sqlite3.connect(DB); c.executescript(SCHEMA)
 c.execute('INSERT INTO campaign VALUES(?,?,?,?,?)',('cross_element_broad_roster_20261004','Cross-element generalization: broad-roster MACE, seeds 123/456/789','3-seed broad-roster single-task subset; not the full model × task matrix','DIAGNOSTIC_ONLY_NOT_SCIENTIFIC_ACCEPTANCE','Three seeds for one broad-roster task. Do not interpret as a full matrix or accepted scientific result.'))
 sources=[
 ('source_plan','training_plan','analysis/task2_cross_element_broad_roster_final_20261006/manifests/seed_replica_training_plan_20261004.json',None,None,'checked_in_plan','Plan records seed 123 and array 456/789; actual job IDs are taken from per-run preflight.'),
 ('source_model_manifest','model_manifest','analysis/task2_cross_element_broad_roster_final_20261006/manifests/model_manifest.json',None,None,'checked_in_manifest','Canonical alias hashes previously recorded; current exact-path hashes match.'),
 ('source_training_script','slurm_script_template','analysis/cross_element_generalization_repair_20261002/run_broad_roster_finetune.slurm',None,None,'template_only_not_exact_submission','Template documents architecture/config but contains an earlier smoke setup and is not asserted to be the exact final 1000-epoch script.'),
 ('source_preflight','remote_preflight','per-run archived preflight.txt',None,'hashes embedded in text','read_directly_current_archive','Preflight binds dataset/Foundation hashes, host, actual job ID, seed, and 1000 epochs.'),
 ('source_log','remote_run_log','per-run archived *_run-{seed}.log',None,'lines 1061-1085','read_directly_current_archive','Final epoch, export, completion, and train/valid/test tables. Whole log SHA values listed per run in run table manifest TSV.'),
 ('source_relocation','archive_move_receipt','/scratch16/pclancy3/yi/MigrationBench_data_archive/campaigns/cross_element_generalization_20261004/ARCHIVE_MOVE_RECEIPT_R1.json',None,None,'read_directly','Same-filesystem rename; counts/bytes match and original locations are compatibility symlinks.'),
 ('source_prior_r2','prior_sql_snapshot','analysis/revision1_evidence_bridge_20261126/cross_element_checkpoint_r2/cross_element_campaign_r2.sqlite',None,None,'read_directly','Prior canonical alias/checkpoint/compiled hashes agree with current exact-path hash evidence.'),
 ('source_final_model_provenance','checked_in_per_seed_provenance','analysis/task2_cross_element_broad_roster_final_20261006/results/provenance/seed{123,456,789}_final_model_provenance.json',None,None,'checked_in_manifest','Prior exact state-dict equality reported; this sidecar does not independently re-evaluate tensors.'),
 ]
 sources.extend((f'log_seed{seed}','remote_run_log',f"{ARCHIVE}/{d['root']}/{d['run']}/{d['log']}",d['logsha'],'lines 1061-1085','read_directly_current_archive','Full log SHA pinned from R2 metadata; current contents directly inspected for final epoch/export/done and metrics.') for seed,d in SEEDS.items())
 c.executemany('INSERT INTO evidence_source VALUES(?,?,?,?,?,?,?)',sources)
 for k,role,path,size,sha in INPUTS:
  c.execute('INSERT INTO input_artifact VALUES(?,?,?,?,?,?)',(k,role,path,size,sha,'preflight.txt exact SHA line; previous payload verification; no rehash in builder'))
 for seed,d in SEEDS.items():
  root=f"{ARCHIVE}/{d['root']}/{d['run']}"
  run_id=f'xe_seed{seed}'
  cfg={'framework':'MACE','num_channels':32,'max_L':1,'r_max_angstrom':6.0,'hidden_irreps':'128x0e + 128x1o','batch_size':32,'valid_batch_size':16,'max_num_epochs':1000,'eval_interval':1,'patience':2000,'ema':True,'ema_decay':0.99,'save_all_checkpoints':True,'keep_checkpoints':True,'save_cpu':True,'energy_key':'energy','forces_key':'forces','forces_weight':10.0,'energy_weight':1.0,'stress_weight':0.0,'device':'cuda','atomic_numbers':[3,11,23,24,25,29,35,42,51,52,55,82],'foundation_sha256':INPUTS[-1][4],'shared_dataset_sha256s':{x[1]:x[4] for x in INPUTS[:3]}}
  status='PREFLIGHT_AND_LOG_SHOW_EPOCH999_EXPORT_AND_DONE_NO_FRESH_SLURM_ACCOUNTING'
  jobev='per-run preflight identifies actual job ID; array task from preflight' if seed in (456,789) else 'per-run preflight actual SLURM_JOB_ID'
  c.execute('INSERT INTO run VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',(run_id,'cross_element_broad_roster_20261004',seed,root,d['job'],d['parent'],d['task'],jobev,json.dumps(cfg,sort_keys=True),999,status,'DIAGNOSTIC_ONLY_NOT_SCIENTIFIC_ACCEPTANCE',f'log_seed{seed}'))
  c.executemany('INSERT INTO run_input VALUES(?,?)',[(run_id,x[0]) for x in INPUTS])
  cpname,cpsize,cpsha=d['checkpoint']; cp_path=f'{root}/{cpname}'
  c.execute('INSERT INTO checkpoint VALUES(?,?,?,?,?,?,?)',(f'checkpoint_seed{seed}_epoch999',run_id,999,cp_path,cpsize,cpsha,'current archive SHA-256 computed once; final epoch verified by log lines 1061-1064'))
  for role,item in [('canonical_model_alias',d['alias']),('log_written_model_export',d['runmodel']),('compiled_model',d['compiled'])]:
   basename,size,sha,mtime=item
   path=f'{root}/{basename}'
   note='Canonical alias: current hash matches model_manifest.json and R2 exactly; same-file status relative to log-written export is not asserted.' if role=='canonical_model_alias' else ('Path explicitly written in training log; stored separately from canonical alias; no alias assumption.' if role=='log_written_model_export' else 'Compiled export path/hash from existing per-seed provenance; current hash checked once.')
   c.execute('INSERT INTO model_artifact VALUES(?,?,?,?,?,?,?,?,?,?,?)',(f'{role}_seed{seed}',run_id,role,basename,path,size,'0644',mtime,sha,'current archive SHA-256 computed once; mode/mtime from stat',note))
  vals={'train':d['train'],'valid':d['valid'],'test':d['test']}
  for split,metrics in vals.items():
   for name,val,units in [('rmse_energy',metrics[0],'meV/atom'),('rmse_force',metrics[1],'meV/angstrom'),('relative_force_rmse',metrics[2],'%')]:
    count=767 if split=='test' else None
    loc='log lines 1071-1078' if split in ('train','valid') else 'log lines 1079-1084; test scope 767 configs at line 22'
    c.execute('INSERT INTO result_metric VALUES(?,?,?,?,?,?,?,?,?,?)',(f'm_{seed}_{split}_{name}',run_id,split,name,val,units,count,'LOG_REPORTED_NOT_INDEPENDENTLY_RECOMPUTED',f'log_seed{seed}',loc))
 c.commit()
 # Portable SQL and minimum completeness checks.
 assert c.execute('PRAGMA quick_check').fetchone()[0]=='ok'
 assert c.execute('PRAGMA foreign_key_check').fetchall()==[]
 expected={'run':3,'input_artifact':4,'checkpoint':3,'model_artifact':9,'result_metric':27,'evidence_source':11,'run_input':12}
 counts={t:c.execute(f'SELECT count(*) FROM {t}').fetchone()[0] for t in expected}
 assert counts==expected,(counts,expected)
 c.close()
 for table in ('run','input_artifact','checkpoint','model_artifact','result_metric'):
  con=sqlite3.connect(DB); con.row_factory=sqlite3.Row
  rows=con.execute(f'SELECT * FROM {table} ORDER BY 1').fetchall()
  with (ROOT/f'{table}.tsv').open('w',newline='') as f:
   w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(rows[0].keys()); w.writerows([r[k] for k in r.keys()] for r in rows)
  con.close()
 manifest={'snapshot_id':'cross_element_campaign_r3_20261201','database':DB.name,'sqlite_user_version':3,'table_counts':counts,'validation':{'quick_check':'ok','foreign_key_violations':0},'payload_policy':'No raw datasets/model/checkpoint payloads copied to Git; each final epoch checkpoint, canonical model alias, log-written run model, and compiled model SHA were checked once; builder reads metadata only.','scope':'3 seeds for one broad-roster task subset; not full matrix and not scientific acceptance.'}
 (ROOT/'snapshot_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps(manifest,indent=2))
if __name__=='__main__': build()
