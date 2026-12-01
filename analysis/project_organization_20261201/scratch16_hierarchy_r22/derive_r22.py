#!/usr/bin/env python3
"""Derive the Scratch16 R22 directory hierarchy from the existing R2 SQLite only.

The source inventory is opened read-only. No filesystem walk or payload reads occur.
"""
from __future__ import print_function
import argparse
import csv
import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime

EXPECTED_ROOT = '/scratch16/pclancy3/yi'
EXPECTED_R2_SHA256 = '496a801ddb9b9b95af8198bede57ac3427abba9cc77ce258062eacbedc42eb4d'
R21_EXPECTED_COUNT = 222
ADDITIONS = {
    'dualx_al_20261129': (
        'X-FORCE / DUAL-X experiments',
        'R22 additive navigation label from the dated project-status map; no payload inspection',
        'Active DUAL-X workspace path family. This label does not assert campaign completeness or result provenance.'),
    'intercalation_r0r1_20261130': (
        'Intercalation campaigns',
        'R22 additive navigation label from the dated project-status map; no payload inspection',
        'Intercalation R0/R1 workspace path family. Project and manuscript identity remain unassessed.'),
    'intercalation_switch_audit_20261130': (
        'Intercalation campaigns',
        'R22 additive navigation label from the dated project-status map; no payload inspection',
        'Intercalation switch-audit workspace path family. Project and manuscript identity remain unassessed.'),
    'shared_infrastructure': (
        'Shared tools and HPC environment',
        'R22 additive navigation label from the dated project-status map; no payload inspection',
        'Shared infrastructure path family. Consumer identity and safe retirement remain unassessed.'),
}
CLASS_FIELDS = ['relative_path', 'navigation_group', 'label_basis', 'label_note',
                'label_scope', 'project_identity_status', 'campaign_identity_status',
                'science_provenance_status', 'classification_source_version']
TSV_FIELDS = ['relative_path', 'parent_path', 'depth', 'top_level_path',
              'navigation_group', 'label_basis', 'label_note', 'label_scope',
              'project_identity_status', 'campaign_identity_status', 'science_provenance_status',
              'direct_child_directories', 'direct_regular_files', 'direct_symlinks',
              'direct_special_entries', 'direct_logical_bytes', 'direct_non_directory_allocated_bytes',
              'recursive_logical_bytes', 'recursive_non_directory_allocated_bytes']


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def normalize_rel(path):
    if path in (None, '', '.'):
        return '.'
    if path.startswith('/') or '..' in path.split('/'):
        raise ValueError('invalid relative path: ' + path)
    return path.rstrip('/')


def read_r21(path):
    records = {}
    with open(path, 'r', newline='') as f:
        reader = csv.DictReader(f, delimiter='\t')
        expected = ['name', 'entry_type', 'logical_bytes', 'allocated_kib_du', 'mtime_utc',
                    'uid', 'gid', 'mode_octal', 'symlink_target', 'name_based_project_group',
                    'classification_basis', 'classification_note']
        if reader.fieldnames != expected:
            raise ValueError('unexpected R21 TSV columns: ' + repr(reader.fieldnames))
        for row in reader:
            if row['entry_type'] != 'd':
                continue
            name = normalize_rel(row['name'])
            if name in records:
                raise ValueError('duplicate R21 label: ' + name)
            records[name] = {
                'relative_path': name,
                'navigation_group': row['name_based_project_group'],
                'label_basis': row['classification_basis'],
                'label_note': row['classification_note'],
                'label_scope': 'PATH_NAVIGATION_ONLY',
                'project_identity_status': 'NOT_ASSESSED',
                'campaign_identity_status': 'NOT_ASSESSED',
                'science_provenance_status': 'NOT_ASSESSED',
                'classification_source_version': 'R21_NAVIGATION_LABEL_COPIED_UNCHANGED',
            }
    if len(records) != R21_EXPECTED_COUNT:
        raise ValueError('expected 222 R21 directory labels, got {}'.format(len(records)))
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source-db', required=True)
    ap.add_argument('--r21-tsv', required=True)
    ap.add_argument('--schema', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--derived-utc', required=True)
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    generated_names = ['R22_NAV_CLASSIFICATION.tsv', 'scratch16_directory_hierarchy_r22.sqlite',
                       'scratch16_directory_hierarchy_r22.tsv', 'snapshot_manifest.json', 'SHA256SUMS']
    existing = [name for name in generated_names if os.path.exists(os.path.join(args.output_dir, name))]
    if existing:
        raise ValueError('refusing to overwrite existing derived package output: ' + ', '.join(existing))
    source_sha = sha256_file(args.source_db)
    if source_sha != EXPECTED_R2_SHA256:
        raise ValueError('R2 source SHA-256 mismatch: ' + source_sha)
    class_sha = sha256_file(args.r21_tsv)
    labels = read_r21(args.r21_tsv)
    source_uri = 'file:{}?mode=ro'.format(os.path.abspath(args.source_db))
    source = sqlite3.connect(source_uri, uri=True)
    source.execute('PRAGMA query_only=ON')
    source.row_factory = sqlite3.Row
    snap = source.execute('''SELECT s.snapshot_id,s.started_utc,s.finished_utc,
        r.root_path,r.entry_count,r.file_count,r.directory_count,r.symlink_count,
        r.special_count,r.error_count,r.logical_bytes,r.allocated_path_sum_bytes,
        r.allocated_unique_inode_bytes
        FROM inventory_root r JOIN inventory_snapshot s USING(snapshot_id)
        WHERE r.root_path=?''', (EXPECTED_ROOT,)).fetchone()
    if not snap or snap['error_count'] != 0 or snap['finished_utc'] is None:
        raise ValueError('R2 inventory root missing, incomplete, or has traversal errors')
    entries = source.execute('''SELECT relative_path,parent_relative_path,depth,entry_type,
        logical_bytes,allocated_bytes FROM inventory_entry
        WHERE root_id=(SELECT root_id FROM inventory_root WHERE root_path=?)''',
        (EXPECTED_ROOT,)).fetchall()
    source.close()
    if len(entries) != snap['entry_count']:
        raise ValueError('R2 row count differs from inventory_root entry_count')
    file_allocated = sum(int(x['allocated_bytes'] or 0) for x in entries if x['entry_type'] == 'FILE')
    if file_allocated != int(snap['allocated_path_sum_bytes']):
        raise ValueError('R2 file allocated-path total does not match inventory_root')
    non_directory_allocated = sum(int(x['allocated_bytes'] or 0) for x in entries
                                  if x['entry_type'] not in ('ROOT', 'DIR'))

    dirs = {'.': {'relative_path': '.', 'parent_path': None, 'depth': 0,
                  'top_level_path': '.', 'direct_child_directories': 0,
                  'direct_regular_files': 0, 'direct_symlinks': 0,
                  'direct_special_entries': 0, 'direct_logical_bytes': 0,
                  'direct_non_directory_allocated_bytes': 0,
                  'recursive_logical_bytes': 0,
                  'recursive_non_directory_allocated_bytes': 0}}
    direct = {'.': {'dirs': [], 'logical': 0, 'allocated': 0}}
    for row in entries:
        if row['entry_type'] == 'ROOT':
            if normalize_rel(row['relative_path']) != '.':
                raise ValueError('R2 ROOT entry path is not the scope root')
            continue
        if row['entry_type'] not in ('ROOT', 'DIR'):
            continue
        path = normalize_rel(row['relative_path'])
        if path in dirs:
            raise ValueError('duplicate directory path ' + path)
        depth = int(row['depth'])
        expected_depth = 0 if path == '.' else len(path.split('/'))
        if depth != expected_depth:
            raise ValueError('depth mismatch for ' + path)
        parent = normalize_rel(row['parent_relative_path']) if row['parent_relative_path'] is not None else None
        if depth == 1 and parent is None:
            parent = '.'
        elif depth > 1 and parent is None:
            raise ValueError('R2 nested directory row has no parent path: ' + path)
        dirs[path] = {'relative_path': path, 'parent_path': parent, 'depth': depth,
                      'top_level_path': path.split('/')[0] if path != '.' else '.',
                      'direct_child_directories': 0, 'direct_regular_files': 0,
                      'direct_symlinks': 0, 'direct_special_entries': 0,
                      'direct_logical_bytes': 0, 'direct_non_directory_allocated_bytes': 0,
                      'recursive_logical_bytes': 0, 'recursive_non_directory_allocated_bytes': 0}
        direct[path] = {'dirs': [], 'logical': 0, 'allocated': 0}
    for path, d in dirs.items():
        if path != '.' and (d['parent_path'] not in dirs):
            raise ValueError('missing parent directory row: ' + str(d['parent_path']))
    for row in entries:
        if row['entry_type'] == 'ROOT':
            continue
        parent = normalize_rel(row['parent_relative_path']) if row['parent_relative_path'] is not None else None
        if int(row['depth']) == 1 and parent is None:
            parent = '.'
        elif parent is None:
            raise ValueError('R2 row has no parent path: ' + str(row['relative_path']))
        if parent not in dirs:
            raise ValueError('inventory parent path is not a directory: ' + parent)
        et = row['entry_type']
        if et == 'DIR':
            p = normalize_rel(row['relative_path'])
            dirs[parent]['direct_child_directories'] += 1
            direct[parent]['dirs'].append(p)
        elif et == 'FILE':
            dirs[parent]['direct_regular_files'] += 1
        elif et == 'SYMLINK':
            dirs[parent]['direct_symlinks'] += 1
        elif et == 'SPECIAL':
            dirs[parent]['direct_special_entries'] += 1
        if et not in ('DIR', 'ROOT'):
            logical = int(row['logical_bytes'] or 0)
            allocated = int(row['allocated_bytes'] or 0)
            dirs[parent]['direct_logical_bytes'] += logical
            dirs[parent]['direct_non_directory_allocated_bytes'] += allocated
            direct[parent]['logical'] += logical
            direct[parent]['allocated'] += allocated
    # Bottom-up recursive sizes include the directory's own immediate entries and descendants.
    for path in sorted(dirs, key=lambda x: (dirs[x]['depth'], x), reverse=True):
        d = dirs[path]
        d['recursive_logical_bytes'] = d['direct_logical_bytes']
        d['recursive_non_directory_allocated_bytes'] = d['direct_non_directory_allocated_bytes']
        for child in direct[path]['dirs']:
            d['recursive_logical_bytes'] += dirs[child]['recursive_logical_bytes']
            d['recursive_non_directory_allocated_bytes'] += dirs[child]['recursive_non_directory_allocated_bytes']
    top_dirs = set(x for x,v in dirs.items() if v['depth'] == 1)
    if set(labels) != top_dirs:
        additions = set(ADDITIONS)
        if set(labels) | additions != top_dirs or set(labels) & additions:
            raise ValueError('R21 labels plus explicit R22 additions do not match R2 top-level dirs')
        for name, (group, basis, note) in ADDITIONS.items():
            labels[name] = {'relative_path': name, 'navigation_group': group,
                            'label_basis': basis, 'label_note': note,
                            'label_scope': 'PATH_NAVIGATION_ONLY',
                            'project_identity_status': 'NOT_ASSESSED',
                            'campaign_identity_status': 'NOT_ASSESSED',
                            'science_provenance_status': 'NOT_ASSESSED',
                            'classification_source_version': 'R22_ADDITIVE_NAVIGATION_LABEL'}
    if set(labels) != top_dirs:
        raise ValueError('every direct-child directory must have exactly one label')
    if len(top_dirs) != 226:
        raise ValueError('expected 226 R2 direct-child directories, got {}'.format(len(top_dirs)))

    classification_path = os.path.join(args.output_dir, 'R22_NAV_CLASSIFICATION.tsv')
    with open(classification_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CLASS_FIELDS, delimiter='\t', lineterminator='\n')
        w.writeheader()
        for key in sorted(labels):
            w.writerow(labels[key])
    final_class_sha = sha256_file(classification_path)

    source_meta = {
        'snapshot_id': 'scratch16_r2_hierarchy_20261201_r22',
        'derived_utc': args.derived_utc,
        'source_root': EXPECTED_ROOT,
        'source_inventory_path': args.source_db,
        'source_inventory_sha256': source_sha,
        'source_inventory_snapshot_id': snap['snapshot_id'],
        'source_scan_started_utc': snap['started_utc'],
        'source_scan_finished_utc': snap['finished_utc'],
        'source_entry_count': int(snap['entry_count']),
        'source_directory_count': int(snap['directory_count']),
        'source_root_logical_bytes': int(snap['logical_bytes']),
        'source_root_file_allocated_path_sum_bytes': int(snap['allocated_path_sum_bytes']),
        'source_root_file_allocated_unique_inode_bytes': int(snap['allocated_unique_inode_bytes']),
        'source_root_non_directory_allocated_bytes': non_directory_allocated,
        'directory_rows': len(dirs),
        'max_depth': max(v['depth'] for v in dirs.values()),
        'navigation_classification_sha256': final_class_sha,
        'classified_top_level_dirs': len(labels),
        'unclassified_top_level_dirs': len(top_dirs - set(labels)),
        'scan_error_count': int(snap['error_count']),
        'source_method': 'Derived by read-only SQL queries from existing R2 SQLite. A synthetic scope-root row is built from inventory_root; R2 direct children have NULL parent_relative_path and are linked to that root. No filesystem rescan; no payload reads; no symlink following.',
        'measurement_boundary': 'Directory metadata and path-summed logical bytes only. Recursive non-directory allocated bytes sum file/symlink/special lstat allocation and exclude directory inode allocation; R2 allocated_path_sum_bytes is the regular-file path sum. These are not quota or reclaimable space. Navigation labels classify folder paths; project/campaign identity and scientific provenance are NOT_ASSESSED.'
    }
    db_path = os.path.join(args.output_dir, 'scratch16_directory_hierarchy_r22.sqlite')
    db = sqlite3.connect(db_path)
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript(open(args.schema, 'r').read())
    db.execute('INSERT INTO snapshot_metadata VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
        tuple(source_meta[k] for k in ['snapshot_id','derived_utc','source_root','source_inventory_path',
        'source_inventory_sha256','source_inventory_snapshot_id','source_scan_started_utc',
        'source_scan_finished_utc','source_entry_count','source_directory_count','source_root_logical_bytes',
        'source_root_file_allocated_path_sum_bytes','source_root_file_allocated_unique_inode_bytes',
        'source_root_non_directory_allocated_bytes','directory_rows',
        'max_depth','navigation_classification_sha256','classified_top_level_dirs',
        'unclassified_top_level_dirs','scan_error_count','source_method','measurement_boundary']))
    fields = ['relative_path','parent_path','depth','top_level_path','direct_child_directories',
              'direct_regular_files','direct_symlinks','direct_special_entries','direct_logical_bytes',
              'direct_non_directory_allocated_bytes','recursive_logical_bytes','recursive_non_directory_allocated_bytes']
    db.executemany('INSERT INTO directory_entry VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                   [tuple(d[k] for k in fields) for d in sorted(dirs.values(), key=lambda x:(x['depth'],x['relative_path']))])
    db.executemany('INSERT INTO top_level_navigation_label VALUES (?,?,?,?,?,?,?,?,?)',
        [(x['relative_path'],x['navigation_group'],x['label_basis'],x['label_note'],x['label_scope'],
          x['project_identity_status'],x['campaign_identity_status'],x['science_provenance_status'],
          x['classification_source_version']) for x in (labels[k] for k in sorted(labels))])
    db.commit()
    db.execute('PRAGMA optimize'); db.commit()
    quick = db.execute('PRAGMA quick_check').fetchone()[0]
    fk = db.execute('PRAGMA foreign_key_check').fetchall()
    if quick != 'ok' or fk:
        raise ValueError('built database integrity failed: {} fk={}'.format(quick,len(fk)))
    db.close()
    os.chmod(db_path, 0o600)

    tsv_path = os.path.join(args.output_dir, 'scratch16_directory_hierarchy_r22.tsv')
    with open(tsv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=TSV_FIELDS, delimiter='\t', lineterminator='\n')
        w.writeheader()
        for d in sorted(dirs.values(), key=lambda x:(x['depth'],x['relative_path'])):
            row = dict(d)
            if d['depth'] > 0:
                label = labels[d['top_level_path']]
                row.update({k:label[k] for k in ['navigation_group','label_basis','label_note','label_scope',
                         'project_identity_status','campaign_identity_status','science_provenance_status']})
            else:
                row.update(dict(navigation_group='ROOT',label_basis='ROOT_PATH',
                    label_note='Scope root; no project classification.',label_scope='PATH_NAVIGATION_ONLY',
                    project_identity_status='NOT_ASSESSED',campaign_identity_status='NOT_ASSESSED',
                    science_provenance_status='NOT_ASSESSED'))
            w.writerow(row)

    manifest = dict(source_meta)
    manifest['r21_source_classification_sha256'] = class_sha
    manifest['r21_source_classification_rows'] = R21_EXPECTED_COUNT
    manifest['r22_additions'] = {k:{'navigation_group':v[0],'label_basis':v[1],'label_note':v[2]} for k,v in ADDITIONS.items()}
    manifest['row_counts'] = {'source_inventory_entries':len(entries),'directory_rows':len(dirs),
                              'top_level_directories':len(top_dirs),'copied_r21_labels':R21_EXPECTED_COUNT,
                              'r22_additive_labels':len(ADDITIONS),'unclassified_top_level_directories':len(top_dirs-set(labels))}
    manifest['outputs'] = {}
    for name in ['schema.sql','queries.sql','derive_r22.py','query_r22.py','validate_r22.py',
                 'export_top_level_summary.py','README.md',
                 'R21_NAV_CLASSIFICATION_SOURCE.tsv',
                 'R22_NAV_CLASSIFICATION.tsv','scratch16_directory_hierarchy_r22.tsv',
                 'scratch16_directory_hierarchy_r22.sqlite']:
        p = os.path.join(args.output_dir,name)
        if os.path.exists(p):
            manifest['outputs'][name]={'bytes':os.path.getsize(p),'sha256':sha256_file(p),
                                      'mode_octal':format(os.stat(p).st_mode & 0o777, '04o')}
    with open(os.path.join(args.output_dir,'snapshot_manifest.json'),'w') as f:
        json.dump(manifest,f,indent=2,sort_keys=True); f.write('\n')
    checksum_names = ['schema.sql','queries.sql','derive_r22.py','query_r22.py','validate_r22.py',
                      'export_top_level_summary.py',
                      'README.md','R21_NAV_CLASSIFICATION_SOURCE.tsv','R22_NAV_CLASSIFICATION.tsv',
                      'scratch16_directory_hierarchy_r22.tsv','scratch16_directory_hierarchy_r22.sqlite',
                      'snapshot_manifest.json']
    with open(os.path.join(args.output_dir,'SHA256SUMS'),'w') as f:
        for name in checksum_names:
            path = os.path.join(args.output_dir,name)
            h = sha256_file(path)
            f.write('{}  {}\n'.format(h,name))
    print(json.dumps({'snapshot_id':source_meta['snapshot_id'],'source_entries':len(entries),
      'directory_rows':len(dirs),'top_level_dirs':len(top_dirs),'R21_labels':R21_EXPECTED_COUNT,
      'R22_additions':len(ADDITIONS),'unclassified':len(top_dirs-set(labels)),
      'max_depth':source_meta['max_depth'],'quick_check':quick,'foreign_key_violations':len(fk),
      'db_sha256':sha256_file(db_path),'tsv_sha256':sha256_file(tsv_path)},sort_keys=True))

if __name__ == '__main__':
    main()
