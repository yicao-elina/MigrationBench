#!/usr/bin/env python3
"""Build an additive, read-only-source overlay for explicit panel/group links."""
import argparse
import hashlib
import json
import os
import pathlib
import sqlite3
import csv
from datetime import datetime, timezone

PINS = {
    'MB_R2_CLAIM_MATRIX': {
        'project': 'MigrationBench',
        'path': '/scratch16/pclancy3/yi/MigrationBench_data_archive/revision1_claim_matrix_snapshots/20261126_r2/claim_matrix_r2.sqlite',
        'sha256': 'bbc13c16855d54760944ba9b98287ef91e578558a4a9e63bfd580296c8e075d2',
        'grain': '639 manuscript inventory rows plus 30 Fig.4 summary crosswalk rows',
        'content_hash_scope': 'FILE_SHA256',
        'scope': 'Submitted Revision 1 source inventory and existing Fig.4 R05 summary map; source SQL status is not scientific acceptance.'
    },
    'MB_R1_CLAIM_MATRIX_TSV': {
        'project': 'MigrationBench',
        'path': 'analysis/manuscript_claim_evidence_matrix_revision1_20261125/MIGRATIONBENCH_R1_CLAIM_EVIDENCE_MATRIX_20261125.tsv',
        'sha256': '8373598837d3525a0702c2be85954ad2335dadd29cb2878b3aff6bc0389072e0',
        'grain': '639 manuscript objects and assertion segments',
        'content_hash_scope': 'FILE_SHA256',
        'scope': 'Submitted Revision 1 claim inventory; lineage labels retained verbatim.'
    },
    'MB_R4_LINEAGE': {
        'project': 'MigrationBench',
        'path': '/scratch16/pclancy3/yi/MigrationBench_data_archive/revision1_lineage_overlays/20261125_r4/migrationbench_r1_lineage_overlay_20261125_r4.sqlite',
        'sha256': 'd033f47913eaf33d61a2ce7b0b0281b90b385d23190890a97f477e2f901896d7',
        'grain': 'lineage result summaries and run records; Fig.4 maps are summary-grain',
        'content_hash_scope': 'FILE_SHA256',
        'scope': 'Pinned R4 lineage overlay; does not provide per-figure-run claim validation.'
    },
    'MB_R05_COVERAGE': {
        'project': 'MigrationBench',
        'path': 'paper/revision1/data_processed/current_release/cr_three_path_coverage_audit_R05.tsv',
        'sha256': '753de574b2e73912500385f3edfbbdd088fae95623975a10c3d8ecab93db3cc3',
        'grain': '30 expected Fig.4 panel by model-family slots',
        'content_hash_scope': 'FILE_SHA256',
        'scope': 'Coverage rows preserve present and missing/excluded slots.'
    },
    'MB_R05_PROFILE': {
        'project': 'MigrationBench',
        'path': 'paper/revision1/data_processed/current_release/cr_three_path_plotted_profiles_R05.tsv',
        'sha256': '705643bbad0220de074853cf11b94eacbe739f6dc8ca5d5c16921374d2e6d398',
        'grain': '29 plotted Fig.4 profile group rows',
        'content_hash_scope': 'FILE_SHA256',
        'scope': 'Aggregate profile rows only; no run/attempt linkage.'
    },
    'MB_R05_MANIFEST': {
        'project': 'MigrationBench',
        'path': 'paper/revision1/data_processed/current_release/cr_three_path_fixed_vs_self_2x3_R05.manifest.json',
        'sha256': 'd4221a019c3a047da022404e6c31a1f3c5896cf6d1d1cb5d1a48ff3f5f590071',
        'grain': 'render/data manifest',
        'content_hash_scope': 'FILE_SHA256',
        'scope': 'Pinned R05 source and processing metadata.'
    },
    'MB_FIG4_PDF': {
        'project': 'MigrationBench',
        'path': 'paper/revision1/figures/main/fig4_NEB_new.pdf',
        'sha256': '7b1016535481017801e07694d86e0d3943613c739d20f821dec83663fcf2cc93',
        'grain': 'figure asset',
        'content_hash_scope': 'FILE_SHA256',
        'scope': 'Submitted Figure 4 PDF asset; hash does not validate its scientific content.'
    }
}

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--r2-db',required=True)
    p.add_argument('--claim-matrix-tsv',required=True)
    p.add_argument('--r4-db',required=True)
    p.add_argument('--r05-coverage',required=True)
    p.add_argument('--r05-profile',required=True)
    p.add_argument('--r05-manifest',required=True)
    p.add_argument('--fig4-pdf',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if os.path.exists(a.output): raise SystemExit('refusing to overwrite output')
    fd=os.open(a.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    actual={
      'MB_R2_CLAIM_MATRIX':sha256(a.r2_db),'MB_R1_CLAIM_MATRIX_TSV':sha256(a.claim_matrix_tsv),
      'MB_R4_LINEAGE':sha256(a.r4_db),'MB_R05_COVERAGE':sha256(a.r05_coverage),
      'MB_R05_PROFILE':sha256(a.r05_profile),'MB_R05_MANIFEST':sha256(a.r05_manifest),
      'MB_FIG4_PDF':sha256(a.fig4_pdf)}
    for key,digest in actual.items():
        if digest!=PINS[key]['sha256']: raise SystemExit(f'input hash mismatch: {key}')
    source_uri='file:'+pathlib.Path(a.r2_db).resolve().as_posix()+'?mode=ro'
    source=sqlite3.connect(source_uri,uri=True)
    if source.execute('PRAGMA quick_check').fetchone()[0]!='ok': raise SystemExit('R2 quick_check failed')
    if source.execute('PRAGMA foreign_key_check').fetchall(): raise SystemExit('R2 FK check failed')
    panel_rows=source.execute("""SELECT matrix_id,source_document,source_location,sql_item_id,sql_panel,
       artifact_pointer,artifact_sha256,registry_status,reproduction_status,lineage_status
       FROM claim_evidence_row WHERE claim_type='FIGURE_PANEL' AND lineage_status='TRACEABLE'
       ORDER BY sql_item_id,sql_panel,matrix_id""").fetchall()
    if len(panel_rows)!=13: raise SystemExit(f'expected 13 explicitly traceable panel rows, found {len(panel_rows)}')
    fig4_rows=source.execute("""SELECT crosswalk_key,r4_result_key,panel,group_key,profile_data_line,
       coverage_data_line,match_status,n_models,n_profile_rows,r05_scientific_statuses,
       r05_publication_statuses,r4_evidence_status,r4_scientific_status,source_r05_key,
       run_attempt_linkage,scientific_acceptance,mapping_grain
       FROM fig4_r05_summary_crosswalk ORDER BY panel,group_key""").fetchall()
    if len(fig4_rows)!=30: raise SystemExit(f'expected 30 existing Fig.4 crosswalk rows, found {len(fig4_rows)}')
    path_key={'in-gap diffusion':'in_gap','within-QL':'within_ql','gap→QL':'gap_to_ql'}
    def verify_r05(path, line_no, expected):
        with open(path, newline='') as handle:
            for number,row in enumerate(csv.DictReader(handle, delimiter='\t'), start=2):
                if number == line_no:
                    if expected(row) is False:
                        raise SystemExit(f'R05 row key mismatch at {path}:{line_no}')
                    return
        raise SystemExit(f'R05 source line missing: {path}:{line_no}')
    for row in fig4_rows:
        (key,r4key,panel,group,profile_line,coverage_line,status,n_models,n_profiles,r05science,
         r05publication,r4evidence,r4science,r05key,run_linkage,acceptance,grain)=row
        expected_observable,expected_path,expected_group=r05key.split(':',2)
        def matches(r):
            return (r.get('observable')==expected_observable and r.get('group')==expected_group and
                    (r.get('path_key')==expected_path or path_key.get(r.get('path_class'))==expected_path))
        verify_r05(a.r05_coverage, coverage_line, matches)
        if profile_line is not None:
            verify_r05(a.r05_profile, profile_line, matches)
    out=sqlite3.connect(a.output)
    out.executescript(pathlib.Path(__file__).with_name('schema.sql').read_text())
    out.executemany('INSERT INTO snapshot_pin VALUES(?,?,?,?,?,?,?)',[
      (k,v['project'],v['path'],v['sha256'],v['grain'],v['scope'],v['content_hash_scope']) for k,v in PINS.items()])
    release='SUBMITTED_REVISION1_2026-11-09_EXPORT'
    for row in panel_rows:
        mid,doc,loc,fig,panel,ptr,artifact_sha,reg,repro,lineage=row
        obj='PANEL:'+mid
        out.execute('INSERT INTO publication_object VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(
          obj,release,doc,loc,'FIGURE_PANEL_REGISTRY_ROW',fig,panel,None,mid,None,lineage,lineage,reg,repro,
          'NOT_ASSESSED','SUBMITTED_RELEASE_CANONICAL','PANEL_REGISTRY_POINTER',
          'Existing explicit panel registry pointer only; no individual run/attempt or raw result row is asserted.'))
        out.execute('INSERT INTO evidence_link VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(
          'LINK:'+obj+':CLAIM_ROW',obj,'MB_R2_CLAIM_MATRIX','SOURCE_CLAIM_MATRIX_ROW',mid,
          PINS['MB_R2_CLAIM_MATRIX']['path'],None,None,lineage,'CLAIM_MATRIX_ROW','NOT_LINKED',
          'Copies the existing source-matrix row key and status; not scientific validation.'))
        out.execute('INSERT INTO evidence_link VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(
          'LINK:'+obj+':FIGURE_ASSET',obj,'MB_R1_CLAIM_MATRIX_TSV','DECLARED_PANEL_ASSET',fig+':'+panel,
          ptr,None,artifact_sha,lineage,'PANEL_ASSET_POINTER','NOT_LINKED',
          'Artifact pointer and hash are inherited verbatim from source matrix; pointer text may list multiple files.'))
    for row in fig4_rows:
        (key,r4key,panel,group,profile_line,coverage_line,status,n_models,n_profiles,r05science,
         r05publication,r4evidence,r4science,r05key,run_linkage,acceptance,grain)=row
        obj='FIG4:'+key
        object_status=status
        lineage='PARTIAL' if status=='PRESENT' else 'MISSING_OR_EXCLUDED'
        loc=f'Fig4 panel {panel}; group {group}; exact manuscript line not keyed by the R2 crosswalk'
        out.execute('INSERT INTO publication_object VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(
          obj,release,'paper/revision1/sn-article-final.tex',loc,'FIGURE_GROUP_SUMMARY','Fig4',panel,group,
          None,key,object_status,lineage,None,None,'NOT_ASSESSED','SUBMITTED_RELEASE_CANONICAL',grain,
          'R4/R05 group-summary mapping only; no per-run attempt, job, model checkpoint, input, or raw output is linked.'))
        out.execute('INSERT INTO evidence_link VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(
          'LINK:'+obj+':R4',obj,'MB_R4_LINEAGE','R4_LINEAGE_SUMMARY',r4key,PINS['MB_R4_LINEAGE']['path'],
          None,None,r4evidence,'LINEAGE_RESULT_SUMMARY','SUMMARY_ONLY',
          f'R4 scientific status={r4science}; R2 scientific_acceptance={acceptance}; preserved from source.'))
        coverage_key=f'line:{coverage_line}|{r05key}'
        out.execute('INSERT INTO evidence_link VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(
          'LINK:'+obj+':R05_COVERAGE',obj,'MB_R05_COVERAGE','R05_COVERAGE_ROW',coverage_key,
          PINS['MB_R05_COVERAGE']['path'],coverage_line,None,status,'COVERAGE_ROW','SUMMARY_ONLY',
          f'n_models={n_models}; n_profile_rows={n_profiles}; R05 scientific statuses={r05science}; publication statuses={r05publication}.'))
        if profile_line is not None:
            profile_key=f'line:{profile_line}|{r05key}'
            out.execute('INSERT INTO evidence_link VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(
              'LINK:'+obj+':R05_PROFILE',obj,'MB_R05_PROFILE','R05_PROFILE_ROW',profile_key,
              PINS['MB_R05_PROFILE']['path'],profile_line,None,'PRESENT','GROUP_PROFILE_ROW','SUMMARY_ONLY',
              'Aggregate plotted-profile row; source key is preserved verbatim.'))
        out.execute('INSERT INTO evidence_link VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(
          'LINK:'+obj+':FIGURE_ASSET',obj,'MB_FIG4_PDF','FIGURE_ASSET','Fig4:PDF',
          PINS['MB_FIG4_PDF']['path'],None,PINS['MB_FIG4_PDF']['sha256'],'PINNED_ASSET','FIGURE_FILE','NOT_LINKED',
          'Asset identity only; no visual/scientific acceptance is inferred.'))
    metadata={
      'snapshot_id':'claim_source_links_20261201_r2',
      'scope':'13 explicit panel registry pointers plus 30 existing Fig.4/R05 summary crosswalk rows',
      'row_counts':'13 panel objects; 30 Fig.4 group summary objects; 145 evidence links',
      'scientific_acceptance':'NOT_ASSESSED for every object',
      'cross_project_claim_links':'NONE; checkpoint identity is not a reviewed claim crosswalk',
      'missing_fig4_policy':'The one MISSING_OR_EXCLUDED coverage slot is preserved; it is not zero attempts.',
      'source_r2_sha256':actual['MB_R2_CLAIM_MATRIX'],
      'built_utc':datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00','Z')
    }
    out.executemany('INSERT INTO snapshot_metadata VALUES(?,?)',metadata.items())
    out.commit()
    result={'quick_check':out.execute('PRAGMA quick_check').fetchone()[0],
      'foreign_key_violations':len(out.execute('PRAGMA foreign_key_check').fetchall()),
      'publication_objects':out.execute('SELECT count(*) FROM publication_object').fetchone()[0],
      'panel_objects':out.execute("SELECT count(*) FROM publication_object WHERE object_type='FIGURE_PANEL_REGISTRY_ROW'").fetchone()[0],
      'fig4_group_objects':out.execute("SELECT count(*) FROM publication_object WHERE object_type='FIGURE_GROUP_SUMMARY'").fetchone()[0],
      'evidence_links':out.execute('SELECT count(*) FROM evidence_link').fetchone()[0],
      'fig4_missing':out.execute("SELECT count(*) FROM publication_object WHERE figure_id='Fig4' AND source_status='MISSING_OR_EXCLUDED'").fetchone()[0]}
    out.close(); source.close()
    os.chmod(a.output, 0o600)
    print(json.dumps(result,indent=2))
    if result['quick_check']!='ok' or result['foreign_key_violations'] or result['publication_objects']!=43 or result['evidence_links']!=145:
        raise SystemExit('overlay validation failed')

if __name__=='__main__': main()
