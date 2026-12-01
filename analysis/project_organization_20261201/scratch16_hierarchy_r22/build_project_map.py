#!/usr/bin/env python3
"""Build a public-safe Scratch16 first-level map from R22 aggregates only."""
from __future__ import print_function
import argparse
import csv
import json


def gb(value):
    return '{:.3f}'.format(float(value)/1e9)


def fmt(value):
    return '{:,}'.format(int(value))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--summary-tsv',default='R22_TOP_LEVEL_SUMMARY.tsv')
    ap.add_argument('--manifest',default='PUBLIC_R22_STATUS_MANIFEST.json')
    ap.add_argument('--output',default='PROJECT_MAP_R22.md')
    args=ap.parse_args()
    rows=list(csv.DictReader(open(args.summary_tsv),delimiter='\t'))
    m=json.load(open(args.manifest))
    if len(rows)!=226:
        raise ValueError('expected exactly 226 first-level directory rows')
    families={}
    convert=['direct_child_directories','nested_real_directories','directory_rows_in_tree',
             'direct_regular_files','recursive_regular_files','direct_symlinks',
             'recursive_symlinks_not_followed','direct_special_entries','recursive_special_entries',
             'direct_logical_bytes','recursive_logical_bytes','recursive_non_directory_allocated_bytes']
    for r in rows:
        for key in convert:r[key]=int(r[key])
        g=r['navigation_group'];x=families.setdefault(g,{'roots':0,'nested_dirs':0,'directory_rows':0,
            'files':0,'symlinks':0,'special':0,'logical':0,'allocated':0})
        x['roots']+=1;x['nested_dirs']+=r['nested_real_directories'];x['directory_rows']+=r['directory_rows_in_tree']
        x['files']+=r['recursive_regular_files'];x['symlinks']+=r['recursive_symlinks_not_followed']
        x['special']+=r['recursive_special_entries'];x['logical']+=r['recursive_logical_bytes']
        x['allocated']+=r['recursive_non_directory_allocated_bytes']
    # Keep the R2 export immutable. Apply only the independently receipted same-filesystem
    # move to a second, explicitly derived current-layout view.
    delta=m.get('post_snapshot_observations',{})
    moved_names=set(delta.get('root_names',[]))
    moved_bytes=sum(int(x['logical_bytes']) for x in delta.get('moved_campaigns',[]))
    moved_alloc=sum(int(x['r2_allocated_path_bytes']) for x in delta.get('moved_campaigns',[]))
    moved_dirs=sum(int(x['directory_count_including_root']) for x in delta.get('moved_campaigns',[]))
    moved_files=sum(int(x['file_count']) for x in delta.get('moved_campaigns',[]))
    row_by_name={r['relative_path']:r for r in rows}
    alias_bytes=sum(int(x['link_text_bytes']) for x in delta.get('roots',[]))
    for x in delta.get('roots',[]):
        r=row_by_name[x['root_name']]
        r['direct_child_directories']=0;r['nested_real_directories']=0;r['directory_rows_in_tree']=0
        r['direct_regular_files']=0;r['recursive_regular_files']=0
        r['direct_symlinks']=1;r['recursive_symlinks_not_followed']=1
        r['direct_special_entries']=0;r['recursive_special_entries']=0
        r['direct_logical_bytes']=0;r['recursive_logical_bytes']=0
        r['recursive_non_directory_allocated_bytes']=int(x['link_text_bytes'])
        r['_post_move_status']='Compatibility symlink alias (receipt-backed; 119 B)'
    archive=row_by_name.get('MigrationBench_data_archive')
    if archive and delta.get('moved_campaigns'):
        archive['nested_real_directories']+=moved_dirs
        archive['directory_rows_in_tree']+=moved_dirs
        archive['recursive_regular_files']+=moved_files
        archive['recursive_logical_bytes']+=moved_bytes
        archive['recursive_non_directory_allocated_bytes']+=moved_alloc
        archive['_post_move_status']='R2 baseline plus same-filesystem move receipt'
    for r in rows:
        r['_post_move_status']=r.get('_post_move_status','Not refreshed after R2')
    # Rebuild overlay family sums after the small, receipt-supported adjustment.
    families={}
    for r in rows:
        g=r['navigation_group'];x=families.setdefault(g,{'roots':0,'nested_dirs':0,'directory_rows':0,
            'files':0,'symlinks':0,'special':0,'logical':0,'allocated':0})
        x['roots']+=1;x['nested_dirs']+=r['nested_real_directories'];x['directory_rows']+=r['directory_rows_in_tree']
        x['files']+=r['recursive_regular_files'];x['symlinks']+=r['recursive_symlinks_not_followed']
        x['special']+=r['recursive_special_entries'];x['logical']+=r['recursive_logical_bytes']
        x['allocated']+=r['recursive_non_directory_allocated_bytes']
    rows.sort(key=lambda r:(-r['recursive_logical_bytes'],r['relative_path']))
    fam_rows=sorted(families.items(),key=lambda kv:(-kv[1]['logical'],kv[0]))
    added=m['added_navigation_labels']
    out=[]
    out += ['# Scratch16 project and folder map — R22 (2026-12-01)','']
    out += ['This map describes only `/scratch16/pclancy3/yi`. It preserves the historical R2 metadata-only snapshot captured 2026-12-01 09:53–10:18 UTC and adds a narrow, receipt-backed overlay for the two cross-element campaigns moved after capture. No R22 filesystem rescan, symlink following, payload inspection, or claim mapping was performed. Folder-family labels are navigation aids, not verified project/campaign identities or scientific provenance.','']
    out += ['## Scratch16 hierarchy','',
      '```text',
      '/scratch16/pclancy3/yi/  [scope root; 104 loose files; 36,844,706 logical bytes]',
      '├── 224 current actual first-level directories + 2 compatibility symlink aliases',
      '│   ├── 41,242 nested actual directories  [derived from R2 + move receipt]',
      '│   ├── 246,336 regular files',
      '│   └── 1,275 symlink entries  [R2 aliases + 2 post-snapshot compatibility aliases]',
      '└── MigrationBench / X-FORCE repositories and their data archives plus independent projects/campaigns',
      '```','']
    out += ['R2 contains 41,467 actual directory rows including scope root `.`, 246,336 regular files, 1,273 symlinks, and zero special entries. At capture, total logical file bytes were **{}**. The receipt-backed overlay preserves the moved directory payloads under the archive and replaces their two former root directories with 119-byte symlinks. Derived current-layout metadata totals are 41,467 actual directories, 246,336 files, and 1,275 symlinks; logical file bytes remain **{}** because symlink entries contribute zero logical bytes. The two aliases have 238 bytes of `lstat` allocation, reported separately. These are metadata-derived path totals, not quota usage or reclaimable space.'.format(fmt(m['root_size_summary']['logical_bytes']),fmt(int(m['root_size_summary']['logical_bytes']))),'']
    if delta:
        out += ['## Verified post-snapshot layout delta','',
          'The archived move receipt records a same-filesystem directory rename after R2 capture. It verifies the two campaign subtrees at the archive destination, unchanged counts/bytes, and relative compatibility symlinks at the former root names. A targeted `lstat`/`readlink` check independently confirmed each current root alias is 119 bytes. The old 594.105 GB and 297.052 GB root entries are historical R2 directory totals; data is reattributed once under the MigrationBench archive family below. Receipt: `{}` in the private owner-scoped Rockfish campaign archive. Link mtimes are recorded in UTC: {} and {}.'.format(delta['move_receipt_id'],delta['roots'][0]['mtime_utc'],delta['roots'][1]['mtime_utc']),
          '', '| R2 first-level directory | R2 logical size | Current root entry | Target classification |',
          '|---|---:|---|---|']
        for x in delta['roots']:
            out.append('| `{}` | {} GB (historical) | 119-byte symlink; mtime `{}` | Payload reattributed under archive family, once |'.format(x['root_name'],x['r2_logical_gb'],x['mtime_utc']))
        out += ['', 'The overlay changes family attribution only for the two receipt-identified subtrees; the two symlinks add 238 bytes of `lstat` allocation, separate from logical file bytes. It does not assert any other post-R2 directory has remained unchanged.','']
    out += ['R21 labels for 222 existing directories are inherited unchanged and **not re-audited in R22**. R22 adds four explicit navigation-only labels using dated project-status context; those do not claim payload or run verification. All 226 rows remain `PATH_NAVIGATION_ONLY`; project identity, campaign identity, and scientific provenance are `NOT_ASSESSED`.','']
    out += ['## Folder-family totals','',
      '| Navigation family (receipt-backed overlay) | First-level actual dirs | First-level symlink aliases | Nested real dirs | Regular files | Symlink aliases (all depths) | Logical GB | Non-directory allocated path bytes |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g,x in fam_rows:
        aliases=sum(1 for r in rows if r['navigation_group']==g and r['relative_path'] in moved_names)
        out.append('| {} | {} | {} | {} | {} | {} | {} | {} |'.format(g,fmt(x['roots']-aliases),fmt(aliases),fmt(x['nested_dirs']),fmt(x['files']),fmt(x['symlinks']),gb(x['logical']),fmt(x['allocated'])))
    out += ['', 'First-level counts distinguish actual directories from the two compatibility symlink aliases. Recursive symlink aliases include all depths. Family logical sums count the relocated payload once under the archive family; root loose files are listed separately above.','']
    out += ['## Largest first-level directories','',
      '| Current first-level name | Navigation family | Nested real dirs | Regular files | Symlink aliases | Logical GB (overlay) | Status/evidence |',
      '|---|---|---:|---:|---:|---:|---|']
    for r in rows[:20]:
        mark=r['_post_move_status']
        out.append('| `{}` | {} | {} | {} | {} | {} | {} |'.format(r['relative_path'],r['navigation_group'],fmt(r['nested_real_directories']),fmt(r['recursive_regular_files']),fmt(r['recursive_symlinks_not_followed']),gb(r['recursive_logical_bytes']),mark))
    out += ['', 'Large directory size does not establish duplication, staleness, or safe cleanup. This map makes no move or deletion recommendation. Preserve active campaign workspaces and restart dependencies until their exact job/run, alias, and artifact identities are reconciled.','']
    out += ['## Four R22 navigation additions','',
      '| First-level path | Navigation family | Basis |',
      '|---|---|---|']
    for name,v in sorted(added.items()):
        out.append('| `{}` | {} | {} |'.format(name,v['navigation_group'],v['label_basis']))
    out += ['', '## Queryable private detail','',
      'The full nested directory TSV and SQLite remain in the private personal Rockfish archive. They contain 41,467 directory rows through depth 18. Query with `query_r22.py` and `QH22_01`–`QH22_06`; `QH22_04/05` expose nested names and remain private. The public repository includes the schema, query definitions, R22 generator, first-level navigation labels, aggregate table, and hashes/row-count pointers only.','',
      'The archive receipt is retained privately; its SHA-256 pointer is recorded in `PUBLIC_R22_STATUS_MANIFEST.json`.']
    with open(args.output,'w') as f:f.write('\n'.join(out)+'\n')
    print('wrote {} roots, {} navigation families'.format(len(rows),len(fam_rows)))

if __name__=='__main__':main()
