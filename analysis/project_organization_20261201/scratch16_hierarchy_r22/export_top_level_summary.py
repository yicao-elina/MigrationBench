#!/usr/bin/env python3
"""Export only top-level folder aggregates from a private R22 SQLite snapshot.

No depth-2+ path is returned, so this output is safe for the public hierarchy map.
"""
from __future__ import print_function
import argparse
import csv
import os
import sqlite3
import sys
from urllib.parse import quote

FIELDS=['relative_path','navigation_group','direct_child_directories',
        'nested_real_directories','directory_rows_in_tree','direct_regular_files',
        'recursive_regular_files','direct_symlinks','recursive_symlinks_not_followed',
        'direct_special_entries','recursive_special_entries','direct_logical_bytes',
        'recursive_logical_bytes','recursive_non_directory_allocated_bytes']
SQL='''SELECT top.relative_path,c.navigation_group,
 top.direct_child_directories,
 sum(all_dirs.direct_child_directories),count(all_dirs.relative_path),
 top.direct_regular_files,sum(all_dirs.direct_regular_files),
 top.direct_symlinks,sum(all_dirs.direct_symlinks),
 top.direct_special_entries,sum(all_dirs.direct_special_entries),
 top.direct_logical_bytes,top.recursive_logical_bytes,
 top.recursive_non_directory_allocated_bytes
 FROM directory_entry AS top
 JOIN top_level_navigation_label AS c ON c.relative_path=top.relative_path
 JOIN directory_entry AS all_dirs ON all_dirs.top_level_path=top.relative_path
 WHERE top.depth=1
 GROUP BY top.relative_path,c.navigation_group,top.direct_child_directories,
 top.direct_regular_files,top.direct_symlinks,top.direct_special_entries,
 top.direct_logical_bytes,top.recursive_logical_bytes,
 top.recursive_non_directory_allocated_bytes
 ORDER BY top.recursive_logical_bytes DESC,top.relative_path'''

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--database',required=True)
    ap.add_argument('--output',default='-')
    args=ap.parse_args()
    uri='file:{}?mode=ro'.format(quote(os.path.abspath(args.database),safe='/'))
    db=sqlite3.connect(uri,uri=True)
    try:
        db.execute('PRAGMA query_only=ON')
        rows=db.execute(SQL).fetchall()
    finally:
        db.close()
    if len(rows)!=226:
        raise ValueError('expected 226 top-level directories, got {}'.format(len(rows)))
    if args.output=='-':
        writer=csv.writer(sys.stdout,delimiter='\t',lineterminator='\n')
        writer.writerow(FIELDS);writer.writerows(rows)
    else:
        with open(args.output,'w',newline='') as f:
            writer=csv.writer(f,delimiter='\t',lineterminator='\n')
            writer.writerow(FIELDS);writer.writerows(rows)
    print('rows=226 nested_paths_exported=0',file=sys.stderr)

if __name__=='__main__':
    main()
