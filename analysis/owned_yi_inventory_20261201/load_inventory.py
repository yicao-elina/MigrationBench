#!/usr/bin/env python3
"""Build a sidecar SQLite catalog from the two dated, allowlisted snapshots."""
import argparse, gzip, hashlib, json, os, pathlib, re, sqlite3

ROOTS = {
    "data": "/data/pclancy3/yi",
    "scratch4": "/scratch4/pclancy3/yi",
}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-inventory',required=True)
    p.add_argument('--scratch4-inventory',required=True)
    p.add_argument('--counts-json',required=True)
    p.add_argument('--data-errors')
    p.add_argument('--scratch4-errors')
    p.add_argument('--output',required=True)
    a=p.parse_args()
    counts=json.load(open(a.counts_json))['counts']
    paths={'data':a.data_inventory,'scratch4':a.scratch4_inventory}
    error_paths={'data':a.data_errors,'scratch4':a.scratch4_errors}
    if os.path.exists(a.output):
        raise SystemExit('refusing to replace existing output: '+a.output)
    con=sqlite3.connect(a.output)
    con.executescript(pathlib.Path(__file__).with_name('schema.sql').read_text())
    for key,root in ROOTS.items():
        info=counts[key]
        summary=info['summary']; snap=key+'_20261201'
        path=paths[key]; digest=hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
        if digest != info['inventory_gzip_sha256']:
            raise SystemExit(f'inventory hash mismatch: {key}')
        con.execute('INSERT INTO snapshot VALUES(?,?,?,?,?,?,?,?,?,?)',(
            snap,root,summary['captured_utc'],'scandir+lstat metadata only; no content read; no symlink follow',
            digest,info['inventory_lines'],summary['counts']['errors'],
            summary['totals']['logical_bytes'],summary['totals']['allocated_file_bytes'],'NONE'))
        seen=0
        with gzip.open(path,'rt',encoding='utf-8') as src:
            rows=[]
            for line in src:
                x=json.loads(line); full=x['path']; base=os.path.basename(full)
                if not (full == root or full.startswith(root + '/')):
                    raise SystemExit(f'out-of-scope path for {root}: {full}')
                rows.append((snap,full,x['entry_type'],int(x.get('size_bytes',0)),
                  int(x.get('allocated_bytes',0)),int(x['uid']),int(x['gid']),x['mode_octal'],
                  int(x['inode']),int(x['device']),int(x['nlink']),int(x['mtime_ns']),base))
                if len(rows)>=10000:
                    con.executemany('INSERT INTO entry VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',rows); seen+=len(rows); rows=[]
            if rows: con.executemany('INSERT INTO entry VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)',rows); seen+=len(rows)
        if seen != info['inventory_lines']:
            raise SystemExit(f'entry count mismatch for {key}: {seen}')
        if error_paths[key]:
            with open(error_paths[key],encoding='utf-8') as src:
                next(src,None)
                for line in src:
                    cells=line.rstrip('\n').split('\t',2)
                    if cells[0] or cells[2]:
                        con.execute('INSERT INTO scan_error VALUES(?,?,?)',(snap,cells[0] or None,cells[2] or cells[1]))
    con.commit()
    con.execute('INSERT INTO queue_snapshot VALUES(?,?,?,?,?,?)',(
      '2026-12-01T03:44:20Z','squeue -u ycao73',36,0,
      'Only /data/pclancy3/yi and /scratch4/pclancy3/yi',0))
    con.commit()
    print(json.dumps({'quick_check':con.execute('PRAGMA quick_check').fetchone()[0],
      'foreign_key_violations':len(con.execute('PRAGMA foreign_key_check').fetchall()),
      'snapshots':con.execute('select count(*) from snapshot').fetchone()[0],
      'entries':con.execute('select count(*) from entry').fetchone()[0]},indent=2))
    con.close()

if __name__=='__main__': main()
