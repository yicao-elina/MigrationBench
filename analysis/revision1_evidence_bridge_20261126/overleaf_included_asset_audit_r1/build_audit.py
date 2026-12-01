#!/usr/bin/env python3
"""Build an exact TeX include-asset bridge from pinned submitted and Overleaf Git commits."""
from __future__ import annotations
import argparse, hashlib, json, re, sqlite3, subprocess, tempfile
from pathlib import Path

SUBMITTED = {
    "source_id":"submitted_revision1", "role":"SUBMITTED_RELEASE",
    "commit":"f924ca6c11236c4b75469e290a0abff884c56c02", "prefix":"paper/revision1",
    "captured":"2026-12-01T07:03:51.531562Z",
}
OVERLEAF = {
    "source_id":"overleaf_main", "role":"LIVE_OVERLEAF",
    "commit":"de5adab0f53f0161878d12eb87a7b58b9196a8d4", "prefix":"revision1",
    "captured":"2026-12-01T07:03:51.531562Z",
}
DOCS = {"MAIN":"sn-article-final.tex", "SI":"sn-article-SI.tex"}
CAPTURED_AT = "2026-12-01T07:03:51.531562Z"
HERE = Path(__file__).resolve().parent
SCHEMA = HERE / "schema.sql"

def git(repo: Path, *args: str, data: bytes|None=None) -> bytes:
    p=subprocess.run(["git","-C",str(repo),*args],input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode: raise RuntimeError(p.stderr.decode(errors="replace"))
    return p.stdout

def get_blob(repo:Path, commit:str, path:str) -> tuple[str,bytes]:
    oid=git(repo,"rev-parse",f"{commit}:{path}").decode().strip()
    return oid,git(repo,"cat-file","blob",oid)

def sha(data:bytes)->str:return hashlib.sha256(data).hexdigest()
def parse_includes(text:str)->list[str]:
    return [x.strip() for x in re.findall(r"\\includegraphics(?:\[[^]]*\])?\s*\{([^}]+)\}",text)]
def tex_caption(text:str, anchor:str)->str:
    at=text.find(anchor)
    if at<0: raise ValueError(f"include anchor absent from TeX: {anchor}")
    start=text.rfind(r"\begin{figure",0,at)
    end=text.find(r"\end{figure}",at)
    if start<0 or end<0: raise ValueError("could not bound Figure 5 environment")
    fragment=text[start:end]
    cap=fragment.find(r"\caption{")
    if cap<0: raise ValueError("Figure 5 has no caption")
    i=cap+len(r"\caption{"); depth=1; out=[]
    while i<len(fragment) and depth:
        c=fragment[i]
        if c=='{' and (i==0 or fragment[i-1] != '\\'): depth+=1
        elif c=='}' and (i==0 or fragment[i-1] != '\\'):
            depth-=1
            if depth==0: break
        out.append(c);i+=1
    return ''.join(out)
def main()->int:
    ap=argparse.ArgumentParser()
    ap.add_argument('--source-repo',required=True,type=Path,help='Git clone containing both pinned source commits')
    ap.add_argument('--current-repo',type=Path,default=HERE.parents[2],help='MigrationBench checkout containing Fig. 5 audit inputs')
    ap.add_argument('--comparison-db',type=Path,default=None,help='R4 Overleaf comparison SQLite')
    ap.add_argument('--output-dir',type=Path,default=HERE)
    a=ap.parse_args(); repo=a.source_repo.resolve(); cur=a.current_repo.resolve(); out=a.output_dir.resolve()
    for rev in (SUBMITTED,OVERLEAF):
        assert git(repo,'cat-file','-e',rev['commit']+'^{commit}') is not None
        rev['tree']=git(repo,'rev-parse',rev['commit']+'^{tree}').decode().strip()
    dbpath=out/'overleaf_included_asset_audit_r1.sqlite'
    if dbpath.exists(): raise FileExistsError(dbpath)
    tex_cache={}; include_rows=[]; manuscript_rows=[]
    for rev in (SUBMITTED,OVERLEAF):
        for role,filename in DOCS.items():
            path=rev['prefix']+'/'+filename; oid,data=get_blob(repo,rev['commit'],path); tex=data.decode('utf-8')
            manuscript_rows.append((rev['source_id'],role,path,oid,sha(data),len(data)))
            tex_cache[(rev['source_id'],role)]=(tex,path)
            for n,inc in enumerate(parse_includes(tex),1):
                logical=inc.removeprefix('paper/')
                repo_path=rev['prefix']+'/'+logical.removeprefix('revision1/')
                asset_oid,asset=get_blob(repo,rev['commit'],repo_path)
                include_rows.append((rev['source_id'],role,n,path,inc,repo_path,asset_oid,sha(asset),len(asset)))
    f5_path='revision1/figures/main/fig5_NEB_main_figure_new.pdf'
    included_f5=[r for r in include_rows if r[4]==f5_path]
    if len(included_f5)!=2: raise AssertionError(f"Expected Fig5 included once per source; got {len(included_f5)}")
    shared_path='paper/revision1/figures/main/fig5_NEB_main_figure (2).pdf'
    soid,sbytes=get_blob(repo,SUBMITTED['commit'],shared_path)
    opath='revision1/figures/main/fig5_NEB_main_figure (2).pdf'
    ooid,obytes=get_blob(repo,OVERLEAF['commit'],opath)
    main_text=tex_cache[(SUBMITTED['source_id'],'MAIN')][0]
    caption=tex_caption(main_text,f5_path)
    audit_path=cur/'paper/revision1/data_processed/current_release/fig5_render_audit.json'
    audit_bytes=audit_path.read_bytes(); audit=json.loads(audit_bytes)
    current_commit=git(cur,'rev-parse','HEAD').decode().strip()
    comparison_db=a.comparison_db or (cur/'analysis/revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/overleaf_revision1_comparison.sqlite')
    compare=sqlite3.connect(f'file:{comparison_db.resolve()}?mode=ro',uri=True)
    drift=compare.execute("SELECT comparison_status,submitted_blob_oid,overleaf_blob_oid,submitted_size_bytes,overleaf_size_bytes FROM file_comparison WHERE relative_path=?",('figures/main/fig5_NEB_main_figure (2).pdf',)).fetchone()
    compare.close()
    if not drift or drift[0]!='CONTENT_CHANGED' or drift[1]!=soid or drift[2]!=ooid: raise AssertionError(('R4 comparison DB disagrees with raw Git commits',drift,soid,ooid))
    f5_bytes=git(repo,'cat-file','blob',included_f5[0][6])
    with tempfile.NamedTemporaryFile(suffix='.pdf') as f:
        f.write(f5_bytes);f.flush()
        p=subprocess.run(['pdftotext','-layout',f.name,'-'],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        figure_text=p.stdout.decode(errors='replace')
    if 'Activation Energy' not in figure_text: raise AssertionError('Expected audited Fig5 render label missing')
    if 'forward peaks' not in caption.lower() or '120 validated' not in caption.lower(): raise AssertionError('Expected Fig5 caption review tokens missing')
    out.mkdir(parents=True,exist_ok=True)
    if dbpath.exists(): dbpath.unlink()
    db=sqlite3.connect(dbpath);db.executescript(SCHEMA.read_text())
    db.execute('INSERT INTO source_revision VALUES (?,?,?,?,?,?)',(SUBMITTED['source_id'],SUBMITTED['role'],SUBMITTED['commit'],SUBMITTED['prefix'],CAPTURED_AT,'Pinned submitted Revision 1 tree from Overleaf comparison capture.'))
    db.execute('INSERT INTO source_revision VALUES (?,?,?,?,?,?)',(OVERLEAF['source_id'],OVERLEAF['role'],OVERLEAF['commit'],OVERLEAF['prefix'],CAPTURED_AT,'Read-only live Overleaf main tree from comparison capture.'))
    db.executemany('INSERT INTO manuscript_file VALUES (?,?,?,?,?,?)',manuscript_rows)
    db.executemany('INSERT INTO included_asset VALUES (?,?,?,?,?,?,?,?,?)',include_rows)
    refed_main=int(any(r[4]==opath.removeprefix('paper/') for r in include_rows if r[0]=='submitted_revision1' and r[1]=='MAIN'))
    refed_si=int(any(r[4]==opath.removeprefix('paper/') for r in include_rows if r[0]=='submitted_revision1' and r[1]=='SI'))
    db.execute('INSERT INTO shared_nonincluded_asset VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',(
        'revision1/figures/main/fig5_NEB_main_figure (2).pdf',shared_path,soid,sha(sbytes),len(sbytes),opath,ooid,sha(obytes),len(obytes),'CONTENT_CHANGED',refed_main,refed_si,
        'Changed shared PDF path is not included by either main text or SI; the included Fig. 5 PDF is fig5_NEB_main_figure_new.pdf and is byte-identical across the two source trees.'))
    for i,src in enumerate((SUBMITTED,OVERLEAF)):
        db.execute('INSERT INTO figure_claim_check VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',(
            f'FIG5_CAPTION_RENDER_STATUS_{i+1}',src['source_id'],'Fig. 5',f5_path,sha(f5_bytes),
            src['prefix']+'/sn-article-final.tex',caption,
            'Rendered PDF text: panel c-d y-axis "Activation Energy (eV)"; panel b color scale "Predicted energy (eV)".',
            json.dumps(audit['source_status_counts'],sort_keys=True),'AUTHOR_REVIEW_REQUIRED','NOT_ASSESSED',
            'The caption language, rendered axis labels, and source status counts are not semantically aligned. The index records the conflict without deciding the scientifically intended quantity or changing claims.'))
    db.commit(); db.execute('PRAGMA optimize'); db.close()
    db=sqlite3.connect(f'file:{dbpath}?mode=ro',uri=True)
    qc=db.execute('PRAGMA quick_check').fetchone()[0];fk=list(db.execute('PRAGMA foreign_key_check')); counts={t:db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ['source_revision','manuscript_file','included_asset','shared_nonincluded_asset','figure_claim_check']};db.close()
    if qc!='ok' or fk: raise AssertionError((qc,fk))
    manifest={'package':'Revision1 Overleaf included-asset bridge R1','captured_at_utc':CAPTURED_AT,'scope':'Read-only source tree and include-edge identity; no PDF or manuscript edits.','sources':[{'source_id':r['source_id'],'role':r['role'],'commit_oid':r['commit'],'tree_oid':r['tree'],'tree_prefix':r['prefix']} for r in (SUBMITTED,OVERLEAF)],'source_documents':[{'source_id':x[0],'role':x[1],'repository_path':x[2],'blob_oid':x[3],'sha256':x[4],'size_bytes':x[5]} for x in manuscript_rows],'counts':counts,'included_fig5':{'logical_path':f5_path,'blob_oid':included_f5[0][6],'sha256':included_f5[0][7],'size_bytes':included_f5[0][8],'same_blob_across_sources':included_f5[0][6]==included_f5[1][6]},'changed_nonincluded_pdf':{'logical_path':'revision1/figures/main/fig5_NEB_main_figure (2).pdf','submitted_blob_oid':soid,'submitted_sha256':sha(sbytes),'submitted_bytes':len(sbytes),'overleaf_blob_oid':ooid,'overleaf_sha256':sha(obytes),'overleaf_bytes':len(obytes),'referenced_by_main':bool(refed_main),'referenced_by_si':bool(refed_si)},'fig5_caption_sha256':sha(caption.encode()),'fig5_source_status_counts':audit['source_status_counts'],'current_repo_context':{'commit':current_commit,'audit_path':str(audit_path.relative_to(cur)),'audit_sha256':sha(audit_bytes)},'comparison_database':{'path':str(comparison_db.relative_to(cur)) if comparison_db.is_relative_to(cur) else 'external_capture_database','sha256':sha(comparison_db.read_bytes())},'figure_label_match_status':'AUTHOR_REVIEW_REQUIRED','science_status':'NOT_ASSESSED','database':{'path':dbpath.name,'bytes':dbpath.stat().st_size,'sha256':sha(dbpath.read_bytes()),'quick_check':qc,'foreign_key_violations':len(fk)}}
    (out/'snapshot_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps(manifest,indent=2))
    return 0
if __name__=='__main__':raise SystemExit(main())
