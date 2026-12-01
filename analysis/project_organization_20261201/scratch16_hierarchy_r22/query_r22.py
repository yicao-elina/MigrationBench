#!/usr/bin/env python3
"""Execute the registered Scratch16 hierarchy R22 queries read-only."""
from __future__ import print_function
import argparse
import csv
import json
import os
import sqlite3
import sys
from urllib.parse import quote

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(HERE, 'scratch16_directory_hierarchy_r22.sqlite')
QUERY_FILE = os.path.join(HERE, 'queries.sql')


def load_queries():
    blocks = {}
    current_id = None
    current = []
    for line in open(QUERY_FILE, 'r'):
        if line.startswith('-- QH22_'):
            if current_id is not None:
                blocks[current_id] = '\n'.join(current).strip()
            current_id = line[3:].split(':', 1)[0].strip()
            current = []
        elif current_id is not None and not line.startswith('--'):
            current.append(line)
    if current_id is not None:
        blocks[current_id] = '\n'.join(current).strip()
    return blocks


def main():
    queries = load_queries()
    ap = argparse.ArgumentParser()
    ap.add_argument('--database', default=DEFAULT_DB)
    ap.add_argument('--query-id', choices=sorted(queries), required=True)
    ap.add_argument('--parameter', help='exact relative top-level path for QH22_05')
    ap.add_argument('--format', choices=('json', 'csv'), default='json')
    args = ap.parse_args()
    if args.query_id == 'QH22_05' and not args.parameter:
        ap.error('QH22_05 requires --parameter')
    uri = 'file:{}?mode=ro'.format(quote(os.path.abspath(args.database), safe='/'))
    db = sqlite3.connect(uri, uri=True)
    try:
        db.execute('PRAGMA query_only=ON')
        cur = db.execute(queries[args.query_id], (args.parameter,) if '?' in queries[args.query_id] else ())
        columns = [x[0] for x in cur.description]
        rows = cur.fetchall()
        if args.format == 'json':
            print(json.dumps({'query_id': args.query_id, 'query_only': True,
                              'columns': columns,
                              'rows': [dict(zip(columns, row)) for row in rows]}, indent=2))
        else:
            writer = csv.writer(sys.stdout)
            writer.writerow(columns)
            writer.writerows(rows)
    finally:
        db.close()

if __name__ == '__main__':
    main()
