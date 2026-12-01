#!/usr/bin/env python3
"""Build exact keyed/source-set links for the non-S3 Revision 1 TABLE_CELL rows.

The builder stores claim coordinates, exact source query keys and selected source
row references. It never joins on submitted result values and never changes claim
status. Missing/hash-drifted inputs remain blocked query records.
"""
from __future__ import annotations
import csv, hashlib, json, os, re, sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
INVENTORY_DIR = ROOT / "analysis/revision1_evidence_bridge_20261126/revision1_table_cell_source_inventory_r1"
INVENTORY_DB = INVENTORY_DIR / "revision1_table_cell_source_inventory_r1.sqlite"
INVENTORY_MANIFEST = INVENTORY_DIR / "snapshot_manifest.json"
CLAIM_TSV = ROOT / "analysis/manuscript_claim_evidence_matrix_revision1_20261125/MIGRATIONBENCH_R1_CLAIM_EVIDENCE_MATRIX_20261125.tsv"
CLAIM_SHA = "8373598837d3525a0702c2be85954ad2335dadd29cb2878b3aff6bc0389072e0"
DB = HERE / "revision1_table_cell_source_links_r1.sqlite"
MANIFEST = HERE / "snapshot_manifest.json"

LABEL_CELLS = {
  "tab:a2_grouped_audit_summary": {(1,3),(2,1),(4,1),(5,1)},
  "tab:resp-a1-reference-sets": {(2,1)},
  "tab:resp-controlled-arms": {(1,4),(2,1),(3,1),(4,1),(7,1),(7,2),(9,1),(10,1)},
  "tab:resp-a3-path-errors": {(2,1),(3,2),(4,1),(5,2),(6,1),(7,2),(8,1),(9,2),(10,2),(11,1),(12,2),(13,2)},
  "tab:resp-a4-scope": {(2,1),(3,1)},
  "tab:resp-a6-shap-fidelity": {(1,3),(2,1),(4,1)},
  "tab:resp-c9-md-endpoints": {(5,1),(11,1)},
  "tab:resp-c10-grouped-split": {(1,3)},
}
PRECISION_GAP = {("tab:resp-controlled-arms",4,6)}
HASH_BLOCKED = {("tab:resp-a3-path-errors",r,3) for r in range(2,13)}
INPUT_MISSING = {("tab:resp-c12-feature-audit",r,2) for r in range(2,7)}

ROW_LABELS = {
 "tab:a2_grouped_audit_summary":{1:"Header",2:"FT-600K",3:"Scratch",4:"Scratch-5%",5:"MPA0"},
 "tab:resp-a1-reference-sets":{1:"Header",2:"Legacy G1",3:"Canonical in-gap",4:"Discarded record"},
 "tab:resp-controlled-arms":{1:"Header",2:"FT-600K",3:"Scratch-600K",4:"Scratch-5%",5:"FT-MultiT",6:"Scratch-MultiT",7:"MPA0 (zero-shot)",8:"Overlap header",9:"Full grouped 600K",10:"Scratch-5% subset"},
 "tab:resp-a3-path-errors":{1:"Header",2:"Q1 Scratch",3:"Q1 FT-600K",4:"Q2 Scratch",5:"Q2 FT-600K",6:"Q3 Scratch",7:"Q3 FT-600K",8:"G1 Scratch",9:"G1 FT-600K",10:"G1 Scratch-5%",11:"G2 Scratch",12:"G2 FT-600K",13:"Within-QL Scratch-600K"},
 "tab:resp-a4-scope":{1:"Header",2:"Cr-doped Sb2Te3",3:"Cu/Li/Na in Sb2Te3",4:"Six dopant-host systems"},
 "tab:resp-a6-shap-fidelity":{1:"Header",2:"FT-600K",3:"FT-MultiT",4:"Scratch-600K",5:"Scratch-MultiT"},
 "tab:resp-c8-force-audit":{1:"Header",2:"Total records inspected",3:"Identically zero force records",4:"Isolated-atom references",5:"Unclassified zero-force records",6:"NEB-derived zero-force records"},
 "tab:resp-c9-md-endpoints":{1:"Header",2:"Foundation MPA-0",3:"Foundation MP-0b3",4:"Foundation OMAT-0",5:"FT-600K seed 123",6:"FT-600K seed 234",7:"FT-600K seed 345",8:"FT-MultiT seed 123",9:"FT-MultiT seed 234",10:"FT-MultiT seed 345",11:"Scratch-600K seed 123",12:"Scratch-600K seed 234",13:"Scratch-600K seed 345",14:"Scratch-MultiT seed 123",15:"Scratch-MultiT seed 234",16:"Scratch-MultiT seed 345"},
 "tab:resp-c10-grouped-split":{1:"Header",2:"Train",3:"Validation",4:"Test"},
 "tab:resp-c11-silhouette":{1:"Header",2:"Original output features Euclidean",3:"Original output features cosine",4:"Z-scored output features",5:"Common neighbour histogram",6:"Z-scored neighbour histogram",7:"t-SNE perplexity 5",8:"t-SNE perplexity 30",9:"t-SNE perplexity 50"},
 "tab:resp-c12-feature-audit":{1:"Header",2:"Frames",3:"Input feature columns",4:"Zero-valued placeholder",5:"Placeholder values equal to zero",6:"Columns retained after removal"},
 "tab:resp-c13-shap-reproduction":{1:"Header",2:"Per-seed metrics",3:"Family-feature aggregate",4:"Seed-feature importance",5:"Frame-aligned attributions"},
}

PANEL_ITEM = {
 "tab:a2_grouped_audit_summary":"Table S2","tab:resp-a1-reference-sets":"Table R1",
 "tab:resp-controlled-arms":"Table R2","tab:resp-a3-path-errors":"Table R3",
 "tab:resp-a4-scope":"Table R4","tab:resp-a6-shap-fidelity":"Table R5",
 "tab:resp-c8-force-audit":"Table R6","tab:resp-c9-md-endpoints":"Table R7",
 "tab:resp-c10-grouped-split":"Table R8","tab:resp-c11-silhouette":"Table R9",
 "tab:resp-c12-feature-audit":"Table R10","tab:resp-c13-shap-reproduction":"Table R11",
}

def sha(path:Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
def stable_id(*parts:str)->str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:24]
def read_csv_rows(rel:str):
    path=ROOT/rel
    delimiter="\t" if path.suffix==".tsv" else ","
    with path.open(newline="",encoding="utf-8") as f:
        return [(n,row) for n,row in enumerate(csv.DictReader(f,delimiter=delimiter),start=2)]
def json_get(obj,path):
    cur=obj
    for piece in path.strip("/").split("/") if path.strip("/") else []:
        if isinstance(cur,list): cur=cur[int(piece)]
        else: cur=cur[piece]
    return cur

def main():
    if DB.exists() or MANIFEST.exists(): raise SystemExit("refusing to overwrite existing output")
    if sha(CLAIM_TSV)!=CLAIM_SHA: raise SystemExit("claim TSV hash mismatch")
    inv_manifest=json.loads(INVENTORY_MANIFEST.read_text())
    if inv_manifest["source_repo_commit"]!="30e99406086aaec85a35ae9867f692e889986dce": raise SystemExit("unexpected base inventory pin")
    inv=sqlite3.connect(f"file:{INVENTORY_DB}?mode=ro",uri=True); inv.row_factory=sqlite3.Row
    inv_pins={ (r["table_panel"],r["source_path"]):dict(r) for r in inv.execute("SELECT * FROM source_pin") }
    generator_rows={r["table_panel"]:dict(r) for r in inv.execute("SELECT * FROM table_generator")}
    cells=[]
    for r in csv.DictReader(CLAIM_TSV.open(newline="",encoding="utf-8"),delimiter="\t"):
        if r["claim_type"]=="TABLE_CELL" and r["sql_item_id"]!="Table S3": cells.append(r)
    if len(cells)!=202: raise SystemExit(f"expected 202 cells; found {len(cells)}")
    manifest_by_id={r["source_object_id"]:r for r in cells}
    if any(r["lineage_status"]!="PARTIAL" for r in cells): raise SystemExit("claim status changed from PARTIAL")
    db=sqlite3.connect(DB); db.execute("PRAGMA foreign_keys=ON"); db.execute("PRAGMA journal_mode=DELETE")
    db.executescript((HERE/"schema.sql").read_text())
    source_ids={}
    pin_rows=[]
    # Recheck every source path against the current worktree, preserving missing/drift states.
    for key,p in sorted(inv_pins.items()):
        path=ROOT/p["source_path"]
        observed=sha(path) if path.is_file() else "0"*64
        status="PIN_MATCH" if path.is_file() and observed==p["expected_sha256"] else ("PIN_MISMATCH_PRESERVED" if path.is_file() else "MISSING_PRESERVED")
        sid=p["source_id"]
        if status!="MISSING_PRESERVED" and observed!=p["sha256"]:
            raise SystemExit(f"source inventory observed SHA drift: {p['source_path']}")
        source_ids[key]=sid
        pin_rows.append((sid,p["table_panel"],p["source_role"],p["source_path"],p["expected_sha256"],observed,path.stat().st_size if path.is_file() else 0,status))
    db.executemany("INSERT INTO source_pin VALUES (?,?,?,?,?,?,?,?)",pin_rows)
    # Generator/evidence pins are themselves retained as rows in the source_pin table.
    for panel,g in generator_rows.items():
        db.execute("INSERT INTO table_generator VALUES (?,?,?,?,?,?,?,?)",(panel,PANEL_ITEM[panel],g["generator_path"],g["generator_sha256"],g["evidence_manifest_path"],g["evidence_manifest_sha256"],g["generator_command"],g["environment"]))

    def pin_rows_status(panel,path): return inv_pins[(panel,path)]["verification_status"]
    # Return semantic source keys for each cell. All selectors use exact row/column/model/path keys,
    # never a submitted numerical value.
    def refs_for(c):
        p=c["sql_panel"]; tr=int(re.search(r"-row(\d+)-col",c["source_object_id"]).group(1)); tc=int(re.search(r"-col(\d+)$",c["source_object_id"]).group(1)); out=[]
        def add(path,relation,kind,key,selector=None,key_cols=None,jp=None,verification=None,agg=None): out.append((path,relation,kind,key,selector,key_cols,jp,verification,agg))
        seed="paper/response_to_reviewers/reviewer_a2_grouped_retraining/data/grouped_seed_comparison.csv"
        neb="paper/response_to_reviewers/reviewer_a2_grouped_retraining/data/grouped_neb_barrier_summary.csv"
        parity="paper/revision1/data_processed/current_release/parity_summary.csv"
        summary="paper/revision1/data_processed/current_release/zero_force_training_summary.json"
        if p=="tab:a2_grouped_audit_summary":
            fam={2:"OMAT-FT",3:"Scratch",4:"Scratch-5%",5:"MPA0"}[tr]
            if tc==2: add(summary,"PRIMARY_SOURCE","JSON_FIELD",{"dataset":{2:"grouped_FT600K",3:"grouped_FT600K",4:"grouped_scratch5"}[tr],"field":"frames"},jp="/files")
            elif tc==3 and tr in (2,3,4,5):
                add(seed,"PRIMARY_SOURCE","AGGREGATE_SET",{"where":{"family":fam},"member_key":["family","seed"],"aggregate":"mean+sample_sd(pathway_1_4_abs_error_eV)"},{"family":fam},["family","seed"],agg="mean+sample_sd")
                add(neb,"SECONDARY_CROSSCHECK","KEYED_ROW_SET",{"where":{"pathway":"1-4","model_id_prefix":{2:"ft600k_omatft",3:"scratch_grouped",4:"scratch5_grouped",5:"ft600k_mpa0"}[tr]},"crosscheck":"absolute_error_ev"},verification="CROSSCHECK_HASH_MISMATCH")
            elif tc==4: add(seed,"PRIMARY_SOURCE","AGGREGATE_SET",{"where":{"family":fam},"aggregate":"COUNT(*)"},{"family":fam},["family","seed"],agg="COUNT(*)")
        elif p=="tab:resp-a1-reference-sets":
            if tr in (2,4):
                record="DFT_reference" if tr==2 else "Foundation_historical_selfNEB"
                path="paper/response_to_reviewers/reviewer_a1_fig3_figs3_update/fig3d_figS3_protocol_side_by_side_audited.csv"
                add(path,"PRIMARY_SOURCE","KEYED_ROW_SET",{"where":{"record":record},"field_by_col":{2:"atoms",3:"images",4:"barrier_eV"}.get(tc)},{"record":record},["record"])
                if tr==2 and tc==4: add("paper/revision1/data_processed/dft_neb_barriers.csv","SECONDARY_CROSSCHECK","KEYED_ROW_SET",{"where":{"path":"1-4"},"crosscheck":"E_act_fwd_eV,n_images"},{"path":"1-4"},["path"])
            elif tr==3:
                path="data/raw_compact/cr81_dft_neb_reference_20261013/rockfish_cr_contract.tsv" if tc in (2,3) else "data/raw_compact/cr81_dft_neb_reference_20261013/rockfish_cr_qe_summary.csv"
                add(path,"PRIMARY_SOURCE","KEYED_ROW_SET",{"where":{"path_id":"2L-Cu__neb-gap-diffuse"},"field_by_col":{2:"nat",3:"num_of_images",4:"qe_forward_activation_eV"}.get(tc)},{"path_id":"2L-Cu__neb-gap-diffuse"},["path_id"])
                if tc==4: add("paper/revision1/data_processed/current_release/fig5_plotted_values.tsv","SECONDARY_CROSSCHECK","KEYED_ROW_SET",{"where":{"column_id":"migration_in_gap_fixed"},"crosscheck":"dft_reference_eV"},{"column_id":"migration_in_gap_fixed"},["column_id"])
        elif p=="tab:resp-controlled-arms":
            if tr in (2,3,4,5,6,7):
                model={2:"FT-600K",3:"Scratch-600K",4:"Scratch-5%",5:"FT-MultiT",6:"Scratch-MultiT",7:"MPA0"}[tr]
                family={2:"OMAT-FT",3:"Scratch",4:"Scratch-5%",5:None,6:None,7:"MPA0"}[tr]
                if tc==2:
                    if tr in (2,3,5,6): add(parity,"PRIMARY_SOURCE","AGGREGATE_SET",{"where":{"model":model,"split":"train"},"aggregate":"unique n_frames; count rows as seeds"},{"model":model,"split":"train"},["model","split","seed"],agg="unique n_frames + count")
                    elif tr==4: add(summary,"PRIMARY_SOURCE","JSON_FIELD",{"dataset":"grouped_scratch5","field":"frames"},jp="/files")
                elif tc==3:
                    if tr in (2,3,5,6): add(parity,"PRIMARY_SOURCE","AGGREGATE_SET",{"where":{"model":model,"split":"test"},"aggregate":"unique n_frames"},{"model":model,"split":"test"},["model","split","seed"],agg="unique n_frames")
                    elif tr in (4,7): add(summary,"PRIMARY_SOURCE","JSON_FIELD",{"dataset":"grouped_scratch5_test" if tr==4 else "grouped_FT600K_test","field":"frames"},jp="/files")
                elif tc==4 and tr in (2,3,4,7):
                    fam=family
                    add(seed,"PRIMARY_SOURCE","AGGREGATE_SET",{"where":{"family":fam},"member_key":["family","seed"],"aggregate":"mean+sample_sd(pathway_1_4_abs_error_eV)"},{"family":fam},["family","seed"],agg="mean+sample_sd")
                elif tc in (5,6):
                    if tr in (2,3,5,6): add(parity,"PRIMARY_SOURCE","AGGREGATE_SET",{"where":{"model":model,"split":"test"},"member_key":["model","split","seed"],"aggregate":"mean+sample_sd(energy_rmse_meV_per_atom or force_rmse_meV_A)"},{"model":model,"split":"test"},["model","split","seed"],agg="mean+sample_sd")
                    elif tr in (4,7): add(seed,"PRIMARY_SOURCE","AGGREGATE_SET",{"where":{"family":family},"member_key":["family","seed"],"field": "energy_rmse_mev_atom" if tc==5 else "force_rmse_mev_A","aggregate":"mean+sample_sd"},{"family":family},["family","seed"],agg="mean+sample_sd")
            elif tr in (9,10):
                path="paper/response_to_reviewers/reviewer_a2_grouped_retraining/data/overlap_full_leakage_audit.json" if tr==9 else "paper/response_to_reviewers/reviewer_a2_grouped_retraining/data/overlap_scratch5_leakage_audit.json"
                field={2:"total_frames",3:"exact_global_fingerprint_matches + exact_local_fingerprint_matches",4:"soap_cosine_distance.min",5:"local_rmsd_comparable_frames",6:"cr_local_species_rmsd_A.min"}[tc]
                add(path,"PRIMARY_SOURCE","JSON_FIELD",{"json_path":"/summaries/train","field":field},jp="/summaries/train")
        elif p=="tab:resp-a3-path-errors":
            if tr==13:
                add("paper/revision1/data_processed/current_release/fig5_family_statistics.csv","PRIMARY_SOURCE","KEYED_ROW_SET",{"where":{"family":"Scratch-600K","column_id":"migration_within_ql_fixed"},"fields":["n","error_mean","error_sd"]},{"family":"Scratch-600K","column_id":"migration_within_ql_fixed"},["family","column_id"])
            elif 2<=tr<=12:
                pathway={2:"Q1",3:"Q1",4:"Q2",5:"Q2",6:"Q3",7:"Q3",8:"G1",9:"G1",10:"G1",11:"G2",12:"G2"}[tr]
                model={2:"Scratch",3:"FT-600K",4:"Scratch",5:"FT-600K",6:"Scratch",7:"FT-600K",8:"Scratch",9:"FT-600K",10:"Scratch-5%",11:"Scratch",12:"FT-600K"}[tr]
                registry="paper/revision1/data_processed/path_registry.csv"
                add(registry,"PRIMARY_SOURCE","KEYED_ROW_SET",{"where":{"name":pathway},"field":"audit_id"},{"name":pathway},["name"])
                audit_id={"Q1":"1-2","Q2":"1-3","Q3":"1-5","G1":"1-4","G2":"1-7"}[pathway]
                prefix={"Scratch":"scratch_grouped","FT-600K":"ft600k_omatft","Scratch-5%":"scratch5_"}[model]
                add(neb,"BLOCKED_INTENDED_SOURCE","AGGREGATE_SET",{"where":{"pathway":audit_id,"model_id_prefix":prefix},"member_key":["pathway","model_id"],"aggregate":"mean+sample_sd(absolute_error_ev); 3 seeds"},verification="BLOCKED_PIN_HASH_MISMATCH",agg="mean+sample_sd")
        elif p=="tab:resp-a4-scope":
            if (tr,tc)==(4,2): add("paper/revision1/appendix/data/endpoint_level_summary.csv","PRIMARY_SOURCE","AGGREGATE_SET",{"filter":"all rows","aggregate":"COUNT(*)","fields":["task_id","system"]},selector={},key_cols=["task_id","system"],agg="COUNT(*)")
        elif p=="tab:resp-a6-shap-fidelity":
            if tr>1:
                family={2:"FT-600K",3:"FT-MultiT",4:"Scratch-600K",5:"Scratch-MultiT"}[tr]
                add("paper/revision1/data_processed/current_release/shap_seed_metrics.csv","PRIMARY_SOURCE","AGGREGATE_SET",{"where":{"model_family":family},"member_key":["model_family","seed"],"field_by_col":{2:"seed",3:"r2_5fold_cv"}.get(tc),"aggregate":"sorted seeds or mean+sample_sd"},{"model_family":family},["model_family","seed"],agg="sorted seeds or mean+sample_sd")
        elif p=="tab:resp-c8-force-audit":
            path="paper/revision1/data_processed/current_release/zero_force_training_manifest.csv"
            filters={2:{},3:{"all_zero_force":"True"},4:{"all_zero_force":"True","zero_force_class":"isolated_atom_reference"},5:{"all_zero_force":"True","zero_force_class":"unclassified_zero_force"},6:{"all_zero_force":"True","source_exporter":"neb_exporter_lineage_present"}}[tr]
            cols=["dataset","frame_index"]
            add(path,"PRIMARY_SOURCE","AGGREGATE_SET",{"where":filters,"aggregate":"COUNT(*)","allow_empty":tr in (5,6)},filters,cols,agg="COUNT(*)")
            if tr in (2,3,5):
                field={2:"total_frames",3:"total_all_zero_force_frames",5:"total_unclassified_zero_force_frames"}[tr]
                add(summary,"SECONDARY_CROSSCHECK","JSON_FIELD",{"json_path":f"/{field}","summary_crosscheck":True},jp=f"/{field}")
        elif p=="tab:resp-c9-md-endpoints":
            if tr>=2:
                audit="paper/revision1/data_processed/current_release/MD15_STATUS_AUDIT_R02.tsv"
                labels={2:("Foundation","MPA-0",None),3:("Foundation","MP-0b3",None),4:("Foundation","OMAT-0",None),
                    5:("FT-600K",None,"123"),6:("FT-600K",None,"234"),7:("FT-600K",None,"345"),
                    8:("FT-MultiT",None,"123"),9:("FT-MultiT",None,"234"),10:("FT-MultiT",None,"345"),
                    11:("Scratch-600K",None,"123"),12:("Scratch-600K",None,"234"),13:("Scratch-600K",None,"345"),
                    14:("Scratch-MultiT",None,"123"),15:("Scratch-MultiT",None,"234"),16:("Scratch-MultiT",None,"345")}
                fam,display,seedval=labels[tr]; sel={"family":fam}
                if display: sel["display_label"]=display
                if seedval: sel["training_seed_or_variant"]=seedval
                keycols=["model_id","family","display_label","training_seed_or_variant"]
                add(audit,"PRIMARY_SOURCE","KEYED_ROW_SET",{"where":sel,"field_by_col":{2:"model identity/seed",3:"last_time_ps",4:"last_time_ps-start_ps"}.get(tc)},sel,keycols)
                model_row=next(row for _,row in read_csv_rows(audit) if all(row.get(k)==str(v) for k,v in sel.items()))
                add("paper/revision1/data_processed/current_release/MD15_FIGURE_DATA_R06G.tsv","SECONDARY_CROSSCHECK","KEYED_ROW_SET",{"where":{"model_id":model_row["model_id"]},"crosscheck":["last_time_ps","status"]},{"model_id":model_row["model_id"]},["model_id"])
                if tc==4: add("paper/revision1/data_processed/current_release/md_protocol_manifest.json","PRIMARY_SOURCE","JSON_FIELD",{"json_path":"/md_protocol/start_step,timestep_fs","derivation":"last_time_ps - start_step*timestep_fs/1000"},jp="/md_protocol")
        elif p=="tab:resp-c10-grouped-split":
            dataset={2:"grouped_FT600K",3:"grouped_FT600K_valid",4:"grouped_FT600K_test"}[tr]
            add(summary,"PRIMARY_SOURCE","JSON_FIELD",{"dataset":dataset,"field_by_col":{2:"frames",3:"sha256[0:12]"}[tc]},jp="/files")
        elif p=="tab:resp-c11-silhouette":
            if tr<=6:
                space={2:"Original output features (6191)",3:"Original output features, cosine",4:"Z-scored output features",5:"Common neighbour histogram (30)",6:"Z-scored neighbour histogram"}[tr]
                path="paper/revision1/data_processed/current_release/fig6_current_original_space_metrics.csv"
                add(path,"PRIMARY_SOURCE","KEYED_ROW_SET",{"where":{"space":space},"field_by_col":{2:"dimensions",3:"silhouette"}[tc]},{"space":space},["space"])
            elif tr>=7:
                perplex={7:"5",8:"30",9:"50"}[tr]
                path="paper/revision1/data_processed/current_release/fig6_current_tsne_sensitivity.csv"
                field={2:"perplexity",3:"silhouette",4:"trustworthiness"}[tc]
                add(path,"PRIMARY_SOURCE","AGGREGATE_SET",{"where":{"perplexity":perplex},"member_key":["perplexity","seed"],"field":field,"aggregate":"identical across seeds; exact equality gate"},{"perplexity":perplex},["perplexity","seed"],agg="seed-equality verified by generator")
        elif p=="tab:resp-c12-feature-audit":
            npz="release/revision1_camera_ready/reproducibility/fig6_current_input.npz"
            add(npz,"BLOCKED_INTENDED_SOURCE","MISSING_SOURCE_EXPECTATION",{"archive_key":"features","field_by_row":{2:"shape[0]",3:"shape[1]",4:"shape[1]-1",5:"count(features[:,-1]==0)",6:"shape[1]-1"}[tr]},verification="BLOCKED_INPUT_MISSING")
            add("paper/revision1/data_processed/current_release/current_analysis_audit.json","CHECK_ONLY","JSON_FIELD",{"json_fields":["feature_shape_before","feature_shape_after","removed_column","removed_column_all_zero"],"known_hash_discrepancy":True},jp="/")
        elif p=="tab:resp-c13-shap-reproduction":
            names={2:"shap_seed_metrics.csv",3:"shap_family_aggregate.csv",4:"shap_seed_feature_importance.csv",5:"shap_frame_aligned_full_campaign.csv"}
            rel=f"analysis/shap_full_campaign_20261101/results/{names[tr]}"
            if tc in (2,3): add(rel,"PRIMARY_SOURCE","AGGREGATE_SET",{"file":names[tr],"aggregate":"CSV shape row or column count"},selector={},key_cols=[],agg="CSV shape")
            elif tc==4: add("paper/revision1/data_processed/current_release/shap_reproduction_check.json","PRIMARY_SOURCE","JSON_FIELD",{"json_record_key":names[tr],"field":"max_abs_numeric_difference","evidence_subtype":"stored check; rerun CSVs absent"},jp=f"/{names[tr]}")
        else: raise SystemExit(f"panel not mapped: {p}")
        return out

    def pin_rows_status(panel,path): return inv_pins[(panel,path)]["verification_status"]
    # Source refs refer to the immutable source inventory pin status. Current hashes are independently rechecked above.
    source_ref_count=0
    for c in cells:
        p=c["sql_panel"]; m=re.search(r"-row(\d+)-col(\d+)$",c["source_object_id"]); tr,tc=map(int,m.groups()); coord=(tr,tc)
        if c["lineage_status"]!="PARTIAL": raise SystemExit("claim status mismatch")
        if coord in LABEL_CELLS.get(p,set()): mapping="LABEL_TEXT"; note="Manuscript label/header/text only; retained as a cell claim and not classified as a numeric result."
        elif (p,tr,tc) in PRECISION_GAP: mapping="SOURCE_PRECISION_GAP"; note="Scratch-5% test force RMSE 342±15 cannot be reproduced from stored 0.1 meV/A per-seed values; preserve source values and do not substitute generated 341."
        elif (p,tr,tc) in HASH_BLOCKED: mapping="BLOCKED_PIN_HASH_MISMATCH"; note="Intended grouped-NEB aggregation set is keyed by path audit_id and model_id prefix over three seeds, but the source file hash differs from its archived evidence pin; no rows linked."
        elif (p,tr,tc) in INPUT_MISSING: mapping="BLOCKED_INPUT_MISSING"; note="The pinned fig6_current_input.npz input is absent. The matched audit JSON is a check-only pointer and does not replace the missing array."
        else:
            mapping="RESOLVED_KEYED_SOURCE_ROWS"
            if p in ("tab:a2_grouped_audit_summary","tab:resp-controlled-arms","tab:resp-a4-scope","tab:resp-a6-shap-fidelity","tab:resp-c8-force-audit","tab:resp-c10-grouped-split","tab:resp-c11-silhouette") and ((p=="tab:a2_grouped_audit_summary" and tc in (2,3,4)) or (p=="tab:resp-controlled-arms" and (tc in (2,3,4,5,6) or tr>=9)) or p in ("tab:resp-a4-scope","tab:resp-a6-shap-fidelity","tab:resp-c8-force-audit","tab:resp-c10-grouped-split","tab:resp-c11-silhouette")):
                mapping="RESOLVED_AGGREGATE_SET"
            elif p=="tab:resp-c13-shap-reproduction" and tc==4: mapping="RESOLVED_STORED_CHECK"
            note="Exact source key and source row/aggregate membership are listed in cell_source_ref; no submitted value is used as a join key."
        if p=="tab:resp-c12-feature-audit" and coord not in LABEL_CELLS.get(p,set()): mapping="BLOCKED_INPUT_MISSING"
        db.execute("INSERT INTO publication_cell VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",(
            c["matrix_id"],p,c["source_object_id"],c["source_document"],c["source_sha256"],c["source_location"],tr,tc,ROW_LABELS[p][tr],c["exact_source_quote_or_value"],"PARTIAL",mapping,"NOT_ASSESSED","NOT_LINKED",note))
        if mapping=="LABEL_TEXT": continue
        for path,relation,kind,key,selector,keycols,jp,verification,agg in refs_for(c):
            pin=inv_pins[(p,path)]; pstatus=pin_rows_status(p,path)
            if verification is None:
                if pstatus=="PIN_MISMATCH_PRESERVED": verification="CROSSCHECK_HASH_MISMATCH" if relation=="SECONDARY_CROSSCHECK" else "BLOCKED_PIN_HASH_MISMATCH"
                elif pstatus=="MISSING_PRESERVED": verification="BLOCKED_INPUT_MISSING"
                elif (p,tr,tc) in PRECISION_GAP and relation=="PRIMARY_SOURCE": verification="SOURCE_PRECISION_GAP"
                elif p=="tab:resp-c13-shap-reproduction" and tc==4: verification="STORED_CHECK_ONLY"
                elif relation=="CHECK_ONLY": verification="STORED_CHECK_ONLY"
                else: verification="RESOLVED"
            if pstatus=="MISSING_PRESERVED" and verification!="BLOCKED_INPUT_MISSING": verification="BLOCKED_INPUT_MISSING"
            if pstatus=="PIN_MISMATCH_PRESERVED" and verification=="RESOLVED": verification="BLOCKED_PIN_HASH_MISMATCH"
            refid=stable_id(c["matrix_id"],source_ids[(p,path)],relation,json.dumps(key,sort_keys=True,ensure_ascii=False))
            members=[]; json_record={}
            if pstatus=="PIN_MATCH" and path.endswith((".csv",".tsv")) and selector is not None:
                for line,row in read_csv_rows(path):
                    okay=True
                    for field,value in selector.items():
                        if field.endswith("__prefix"):
                            if not row.get(field[:-8],"").startswith(value): okay=False; break
                        elif field.endswith("__in"):
                            if row.get(field[:-4],"") not in value: okay=False; break
                        elif row.get(field)!=str(value): okay=False; break
                    if okay:
                        cols=keycols or list(selector)
                        rowkey={col:row.get(col,"") for col in cols if not col.endswith(("__prefix","__in"))}
                        members.append((line,rowkey))
                if not members and not key.get("allow_empty",False): raise SystemExit(f"resolved query returned 0 rows for {c['matrix_id']} {path} {selector}")
            elif pstatus=="PIN_MATCH" and path.endswith(".json") and jp:
                j=json.loads((ROOT/path).read_text())
                val=json_get(j,jp)
                if "dataset" in key and jp=="/files":
                    arr=j["files"]; idx=next(i for i,v in enumerate(arr) if v.get("dataset")==key["dataset"])
                    json_record={"pointer":f"/files/{idx}","where":{"dataset":key["dataset"]},"fields":key.get("field_by_col",key.get("field"))}
                else: json_record={"pointer":jp,"selector":key}
            src_rows={"member_count":len(members),"aggregate":agg,"json_record":json_record}
            db.execute("INSERT INTO cell_source_ref VALUES (?,?,?,?,?,?,?,?)",(refid,c["matrix_id"],source_ids[(p,path)],relation,kind,json.dumps(key,sort_keys=True,ensure_ascii=False),json.dumps(src_rows,sort_keys=True,ensure_ascii=False),verification))
            for line,rowkey in members:
                keyjson=json.dumps(rowkey,sort_keys=True,ensure_ascii=False,separators=(",",":"))
                db.execute("INSERT OR IGNORE INTO source_row_ref VALUES (?,?,?)",(source_ids[(p,path)],line,keyjson))
                db.execute("INSERT OR IGNORE INTO cell_source_row_link VALUES (?,?,?)",(refid,source_ids[(p,path)],line))
            source_ref_count+=1
    # Freeze audit provenance and exact intended categorization.
    db.executemany("INSERT INTO snapshot_metadata VALUES (?,?)",[
      ("source_repo_commit","706ec3eb391c78f547b238e5df3d29c51f002196"),
      ("claim_tsv_sha256",CLAIM_SHA),
      ("source_inventory_manifest_sha256",sha(INVENTORY_MANIFEST)),
      ("claim_status","all 202 rows remain PARTIAL"),("science_status","NOT_ASSESSED"),("run_attempt_status","NOT_LINKED"),
      ("join_policy","only explicit coordinates, natural-key fields, and aggregate membership; never submitted result values")])
    db.commit()
    quick=db.execute("PRAGMA quick_check").fetchone()[0]; fk=db.execute("PRAGMA foreign_key_check").fetchall()
    counts={r[0]:r[1] for r in db.execute("SELECT mapping_status,count(*) FROM publication_cell GROUP BY 1")}
    link_count=db.execute("SELECT count(*) FROM cell_source_ref").fetchone()[0]
    row_ref_count=db.execute("SELECT count(*) FROM cell_source_row_link").fetchone()[0]
    exact_count=sum(counts.get(s,0) for s in ("RESOLVED_KEYED_SOURCE_ROWS","RESOLVED_AGGREGATE_SET","RESOLVED_STORED_CHECK"))
    if quick!="ok" or fk or len(cells)!=202 or exact_count!=152 or counts.get("BLOCKED_INPUT_MISSING")!=5 or counts.get("BLOCKED_PIN_HASH_MISMATCH")!=11 or counts.get("LABEL_TEXT")!=33 or counts.get("SOURCE_PRECISION_GAP")!=1:
        db.close(); DB.unlink(missing_ok=True); raise SystemExit(f"unexpected integrity/counts: {quick}, {len(fk)}, {counts}")
    db.close(); os.chmod(DB,0o600)
    manifest={"snapshot_id":"revision1_table_cell_source_links_r1","schema_version":1,"source_repo_commit":"706ec3eb391c78f547b238e5df3d29c51f002196",
      "database":{"path":DB.name,"bytes":DB.stat().st_size,"sha256":sha(DB),"mode":"0600","quick_check":quick,"foreign_key_violations":len(fk)},
      "counts":{"publication_cell":202,"exact_keyed_or_aggregate":152,"blocked_or_check_only":17,"label_text":33,"source_ref":link_count,"source_row_membership":row_ref_count,"mapping_status":counts},
      "pin_exceptions":{"grouped_neb_barrier_summary":"expected 2961a604..., observed b6bc4105...; blocks 11 R3 aggregates; S2 grouped seed CSV remains primary and matched, NEB pin only secondary cross-check", "fig6_current_input.npz":"missing; blocks 5 R10 source-array links; current_analysis_audit.json is check-only", "r2_scratch5_force_rmse":"source precision gap 342±15 versus generated 341 from 0.1 meV/A rows", "missing_generator_outputs":12},
      "source_pins":[{"table_panel":p[1],"source_role":p[2],"source_path":p[3],"expected_sha256":p[4],"observed_sha256":p[5],"byte_size":p[6],"pin_status":p[7]} for p in pin_rows],
      "status_boundary":{"claim_evidence":"PARTIAL for every cell","science":"NOT_ASSESSED","run_attempt":"NOT_LINKED"},
      "source_inventory_manifest_path":"analysis/revision1_evidence_bridge_20261126/revision1_table_cell_source_inventory_r1/snapshot_manifest.json",
      "source_inventory_manifest_sha256":sha(INVENTORY_MANIFEST)}
    MANIFEST.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n")
    sums=[]
    for f in sorted(HERE.iterdir()):
      if f.is_file() and f.name!="SHA256SUMS": sums.append(f"{sha(f)}  {f.name}\n")
    (HERE/"SHA256SUMS").write_text("".join(sums))
    print(f"PASS: {counts}; refs={link_count}, row-memberships={row_ref_count}; quick_check=ok, FK=0")

if __name__=="__main__": main()
