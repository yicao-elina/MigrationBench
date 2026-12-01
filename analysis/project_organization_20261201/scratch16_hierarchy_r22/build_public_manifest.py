#!/usr/bin/env python3
"""Build a public aggregate-only pointer manifest; never exports nested paths."""
from __future__ import print_function
import argparse
import hashlib
import json

EXPECTED_ADDITIONS = {'dualx_al_20261129','intercalation_r0r1_20261130',
                     'intercalation_switch_audit_20261130','shared_infrastructure'}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--snapshot-manifest',required=True)
    ap.add_argument('--archive-receipt',required=True)
    ap.add_argument('--post-snapshot-overlay')
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    m=json.load(open(args.snapshot_manifest))
    r=json.load(open(args.archive_receipt))
    overlay=json.load(open(args.post_snapshot_overlay)) if args.post_snapshot_overlay else None
    additions=m.get('r22_additions',{})
    if set(additions)!=EXPECTED_ADDITIONS:
        raise ValueError('unexpected R22 label set')
    if r['source']['r2_inventory_sha256']!=m['source_inventory_sha256']:
        raise ValueError('receipt does not identify the R2 source in manifest')
    if r['outputs']['scratch16_directory_hierarchy_r22.sqlite']['sha256']!=m['outputs']['scratch16_directory_hierarchy_r22.sqlite']['sha256']:
        raise ValueError('SQLite hash differs between receipt and manifest')
    if r['outputs']['scratch16_directory_hierarchy_r22.tsv']['sha256']!=m['outputs']['scratch16_directory_hierarchy_r22.tsv']['sha256']:
        raise ValueError('TSV hash differs between receipt and manifest')
    if r['validation']['result']!='PASS' or r['validation']['query_row_counts']['QH22_06_unclassified']!=0:
        raise ValueError('Rockfish validation receipt is not complete')
    public={
      'manifest_version':1,
      'snapshot_id':m['snapshot_id'],
      'derived_utc':m['derived_utc'],
      'scope_root':m['source_root'],
      'scope_boundary':'Metadata-only hierarchy derived from the existing R2 SQLite inventory. No filesystem rescan, no payload reads, and no symlink following.',
      'source_r2':{'snapshot_id':m['source_inventory_snapshot_id'],'sha256':m['source_inventory_sha256'],
                   'entry_count':m['source_entry_count'],'directory_count':m['source_directory_count'],
                   'scan_started_utc':m['source_scan_started_utc'],'scan_finished_utc':m['source_scan_finished_utc']},
      'aggregate_counts':{'directory_rows':m['directory_rows'],'max_depth':m['max_depth'],
                          'top_level_directories':m['classified_top_level_dirs'],
                          'copied_r21_labels':m['r21_source_classification_rows'],
                          'r22_additive_labels':len(additions),
                          'unclassified_top_level_directories':m['unclassified_top_level_dirs']},
      'root_size_summary':{'logical_bytes':m['source_root_logical_bytes'],
                           'loose_root_logical_bytes':r['validation']['root_direct_counts']['loose_logical_bytes'],
                           'loose_root_regular_files':r['validation']['root_direct_counts']['loose_regular_files'],
                           'direct_real_child_directories':r['validation']['root_direct_counts']['real_child_directories'],
                           'loose_root_symlink_aliases_not_followed':r['validation']['root_direct_counts']['loose_symlink_aliases'],
                           'file_allocated_path_sum_bytes':m['source_root_file_allocated_path_sum_bytes'],
                           'file_allocated_unique_inode_bytes':m['source_root_file_allocated_unique_inode_bytes'],
                           'all_non_directory_allocated_path_bytes':m['source_root_non_directory_allocated_bytes'],
                           'interpretation':'Path metadata sums; not quota usage or reclaimable bytes.'},
      'inherited_classification_policy':{'count':222,'status':'INHERITED_NOT_REAUDITED',
        'details':'R21 navigation group, basis, and note values are carried forward unchanged; R22 does not claim fresh content review.'},
      'added_navigation_labels':{k:{'navigation_group':v['navigation_group'],'label_basis':v['label_basis'],
                                    'label_note':v['label_note']} for k,v in sorted(additions.items())},
      'classification_boundary':{'label_scope':'PATH_NAVIGATION_ONLY','project_identity_status':'NOT_ASSESSED',
                                 'campaign_identity_status':'NOT_ASSESSED','science_provenance_status':'NOT_ASSESSED',
                                 'nested_directory_paths_in_public_repo':False},
      'navigation_family_rollups':r['validation']['navigation_family_rollups'],
      'private_rockfish_archive':'Private personal Rockfish archive; path withheld from the public repository.',
      'private_assets':{
        'hierarchy_sqlite':{'bytes':r['outputs']['scratch16_directory_hierarchy_r22.sqlite']['bytes'],
                            'sha256':r['outputs']['scratch16_directory_hierarchy_r22.sqlite']['sha256'],
                            'mode_octal':r['outputs']['scratch16_directory_hierarchy_r22.sqlite']['mode_octal'],
                            'quick_check':r['outputs']['scratch16_directory_hierarchy_r22.sqlite']['quick_check'],
                            'foreign_key_violations':r['outputs']['scratch16_directory_hierarchy_r22.sqlite']['foreign_key_violations']},
        'hierarchy_tsv':{'bytes':r['outputs']['scratch16_directory_hierarchy_r22.tsv']['bytes'],
                         'sha256':r['outputs']['scratch16_directory_hierarchy_r22.tsv']['sha256'],
                         'directory_rows':r['outputs']['scratch16_directory_hierarchy_r22.tsv']['directory_rows']},
        'archive_receipt_sha256':sha(args.archive_receipt)},
      'query_row_counts':r['validation']['query_row_counts'],
      'queries':'queries.sql; execute with query_r22.py and --database pointing to the private Rockfish SQLite path.'
    }
    if overlay:
        public['post_snapshot_observations']=overlay['post_snapshot_observations']
        public['current_layout_overlay']=overlay['current_layout_overlay']
        public['post_move_family_rollups']=overlay['post_move_family_rollups']
    with open(args.output,'w') as f:json.dump(public,f,indent=2,sort_keys=True);f.write('\n')
    print(json.dumps({'output':args.output,'sha256':sha(args.output),'nested_paths_included':False},sort_keys=True))

if __name__=='__main__':
    main()
