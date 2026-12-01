#!/usr/bin/env python3
"""Validate the R22 package, row totals, classification boundaries and SQLite integrity."""
from __future__ import print_function
import argparse
import csv
import hashlib
import json
import os
import sqlite3

HERE = os.path.dirname(os.path.abspath(__file__))
ADDITIONS = {'dualx_al_20261129','intercalation_r0r1_20261130',
             'intercalation_switch_audit_20261130','shared_infrastructure'}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--package-dir',default=HERE)
    ap.add_argument('--source-db',help='optional R2 source database for byte-level input revalidation')
    args=ap.parse_args(); package_root=os.path.abspath(args.package_dir)
    manifest=json.load(open(os.path.join(package_root,'snapshot_manifest.json')))
    for name,info in manifest['outputs'].items():
        path=os.path.join(package_root,name)
        assert os.path.isfile(path), 'missing output '+name
        assert os.path.getsize(path)==info['bytes'], 'size mismatch '+name
        assert sha(path)==info['sha256'], 'hash mismatch '+name
    source_path=os.path.join(package_root,'R21_NAV_CLASSIFICATION_SOURCE.tsv')
    assert sha(source_path)==manifest['r21_source_classification_sha256']
    if args.source_db:
        assert sha(args.source_db)==manifest['source_inventory_sha256']
    cls=list(csv.DictReader(open(os.path.join(package_root,'R22_NAV_CLASSIFICATION.tsv'),newline=''),delimiter='\t'))
    assert len(cls)==226
    assert len([x for x in cls if x['classification_source_version']=='R21_NAVIGATION_LABEL_COPIED_UNCHANGED'])==222
    new=set(x['relative_path'] for x in cls if x['classification_source_version']=='R22_ADDITIVE_NAVIGATION_LABEL')
    assert new==ADDITIONS
    for row in cls:
        assert row['label_scope']=='PATH_NAVIGATION_ONLY'
        assert row['project_identity_status']=='NOT_ASSESSED'
        assert row['campaign_identity_status']=='NOT_ASSESSED'
        assert row['science_provenance_status']=='NOT_ASSESSED'
    dbpath=os.path.join(package_root,'scratch16_directory_hierarchy_r22.sqlite')
    mode=os.stat(dbpath).st_mode & 0o777
    assert mode==0o600, 'Rockfish SQLite mode must be 0600'
    db=sqlite3.connect('file:'+dbpath+'?mode=ro',uri=True)
    try:
        db.execute('PRAGMA query_only=ON')
        quick=db.execute('PRAGMA quick_check').fetchone()[0]
        fk=db.execute('PRAGMA foreign_key_check').fetchall()
        assert quick=='ok' and not fk, 'SQLite integrity failure'
        db.row_factory=sqlite3.Row
        meta=db.execute('SELECT * FROM snapshot_metadata').fetchone()
        assert meta is not None
        directory_count=db.execute('SELECT count(*) FROM directory_entry').fetchone()[0]
        top_count=db.execute('SELECT count(*) FROM directory_entry WHERE depth=1').fetchone()[0]
        class_count=db.execute('SELECT count(*) FROM top_level_navigation_label').fetchone()[0]
        unlabeled=db.execute('SELECT count(*) FROM directory_entry d LEFT JOIN top_level_navigation_label c ON c.relative_path=d.relative_path WHERE d.depth=1 AND c.relative_path IS NULL').fetchone()[0]
        root_row=db.execute("SELECT direct_logical_bytes,direct_non_directory_allocated_bytes,recursive_logical_bytes,recursive_non_directory_allocated_bytes FROM directory_entry WHERE relative_path='.'").fetchone()
        top_sums=db.execute('SELECT sum(recursive_logical_bytes),sum(recursive_non_directory_allocated_bytes) FROM directory_entry WHERE depth=1').fetchone()
        assert directory_count==manifest['directory_rows']
        assert top_count==226 and class_count==226 and unlabeled==0
        assert root_row[2]==manifest['source_root_logical_bytes']
        assert root_row[0]+top_sums[0]==root_row[2]
        assert root_row[3]==manifest['source_root_non_directory_allocated_bytes']
        assert root_row[1]+top_sums[1]==root_row[3]
        assert meta['source_inventory_sha256']==manifest['source_inventory_sha256']
        assert meta['source_entry_count']==manifest['source_entry_count']
    finally:
        db.close()
    checks=[]
    for line in open(os.path.join(package_root,'SHA256SUMS')):
        h,name=line.rstrip('\n').split('  ',1)
        assert sha(os.path.join(package_root,name))==h, 'checksum mismatch '+name
        checks.append(name)
    print(json.dumps({'result':'PASS','directory_rows':directory_count,'top_level_directories':top_count,
      'copied_R21_labels':222,'R22_additive_labels':4,'unclassified_top_level_directories':unlabeled,
      'quick_check':quick,'foreign_key_violations':len(fk),'source_inventory_sha256':manifest['source_inventory_sha256'],
      'root_recursive_logical_bytes':root_row[2],'root_loose_logical_bytes':root_row[0],
      'sqlite_mode_octal':format(mode,'04o'),
      'checksummed_files':len(checks)},sort_keys=True))

if __name__=='__main__':
    main()
