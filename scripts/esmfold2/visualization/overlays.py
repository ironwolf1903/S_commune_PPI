"""Read-only structure/SAE inputs; allele-wise N-terminus-through-HD overlays."""
from collections import defaultdict
from importlib.metadata import version
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.collections import LineCollection
import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices

from ..common import (load_manifest, load_config, read_tsv, write_tsv, save_json,
                      file_sha, digest, target_directory, selected_path, lock)
from ..prediction.predict import run_root, valid_sample, sample_fingerprint
from ..structures import read_structure
from ..sae_annotation.annotate import feature_dictionary
from .cartoon import secondary_structure, draw_cartoon

FIT_LABELS = {"hd": "HD", "pre_hd": "pre-HD", "pre_hd_plus_hd": "pre-HD + HD"}


def fit_bounds(model, region):
    start, end = model["bounds"]
    return {"hd": (start, end), "pre_hd": (0, start), "pre_hd_plus_hd": (0, end)}[region]


def boundary(target, annotations):
    rows = []
    for member in target.get("members", [target]):
        for key in (member["protein_id"], member.get("original_protein_id", "")):
            rows.extend(annotations.get(key, []))
    bounds = set()
    for row in rows:
        if int(row["protein_length"]) != target["length"]:
            raise ValueError(f"Annotation length mismatch: {target['protein_id']}")
        if row["has_homeodomain"].lower() != "true":
            continue
        start, end = int(row["selected_env_from"]), int(row["selected_env_to"])
        if not 1 <= start <= end <= target["length"]:
            raise ValueError("Invalid homeodomain envelope")
        bounds.add((start - 1, end))
    if len(bounds) != 1:
        raise ValueError(f"Missing/conflicting homeodomain boundaries: {target['protein_id']}: {bounds}")
    return next(iter(bounds))


def residue_pairs(a, b):
    aligner = PairwiseAligner(mode="global")
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -.5
    aligned = aligner.align(a, b)[0].aligned
    return (np.concatenate([np.arange(start, end) for start, end in blocks]) for blocks in aligned)


def rigid_fit(moving, fixed):
    a, b = moving.mean(0), fixed.mean(0)
    if np.linalg.matrix_rank(moving - a) < 2 or np.linalg.matrix_rank(fixed - b) < 2:
        raise ValueError("Degenerate superposition coordinates")
    u, _, vt = np.linalg.svd((moving - a).T @ (fixed - b))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    translation = b - a @ rotation
    rmsd = np.sqrt(np.mean(np.sum((moving @ rotation + translation - fixed) ** 2, axis=1)))
    return rotation, translation, float(rmsd)


def fit_model(model, anchor, settings):
    region = settings.get("fit_region", "hd")
    start, end = fit_bounds(model, region)
    ast, aend = fit_bounds(anchor, region)
    if end <= start or aend <= ast:
        raise ValueError(f"Empty {region} fitting region")
    i, j = residue_pairs(model["target"]["sequence"][start:end], anchor["target"]["sequence"][ast:aend])
    i, j = i + start, j + ast
    valid = (model["plddt"][i] >= settings["min_plddt"]) & (anchor["plddt"][j] >= settings["min_plddt"])
    i, j = i[valid], j[valid]
    if len(i) < settings["min_fit_positions"]:
        raise ValueError(f"Too few confident {region} pairs for {model['target']['protein_id']}: {len(i)}")
    rotation, translation, rmsd = rigid_fit(model["ca"][i], anchor["ca"][j])
    return model["ca"][:model["bounds"][1]] @ rotation + translation, rmsd, i, j


def allele_key(value):
    return ("NOVEL" in value, int(re.search(r"\d+$", value).group()), value)


def draw(groups, hd, locus, vmax, feature_id, output, settings):
    alleles = sorted(groups) if locus == 'Ab' else sorted(groups, key=allele_key)
    nrows = (len(alleles) + 2) // 3
    fig = plt.figure(figsize=(15, 4.4 * max(2,nrows) + 1.4))
    norm = Normalize(0, vmax)
    cmap = plt.get_cmap("magma")
    cartoon = settings.get("representation", "ca_trace") == "cartoon"
    fit_label = FIT_LABELS[settings.get("fit_region", "hd")]
    for panel, allele in enumerate(alleles):
        models = groups[allele]
        ax = fig.add_subplot(nrows, 3, panel + 1)
        all_coords = np.vstack([m["display"][:, :2] for m in models])
        if cartoon:
            all_coords = draw_cartoon(ax, models, norm, cmap, settings)
        for model in ([] if cartoon else sorted(models, key=lambda m: (bool(m["target"].get("reference_count")), m["target"]["protein_id"]))):
            coords = model["display"]
            segments = np.stack([coords[:-1], coords[1:]], axis=1)
            # Do not draw a false continuous bond across a broken backbone.
            intact = np.linalg.norm(coords[1:] - coords[:-1], axis=1) <= 4.5
            score = (model["activation"][:-1] + model["activation"][1:]) / 2
            colors = cmap(norm(score))
            confident = np.minimum(model["plddt"][:len(coords)-1], model["plddt"][1:len(coords)]) >= settings["min_plddt"]
            is_ref = bool(model["target"].get("reference_count"))
            colors[:, 3] = np.where(confident, .95 if is_ref else .65, .25)
            if is_ref:
                ax.add_collection(LineCollection(segments[intact, :, :2], colors="#444444", linewidths=2.3, alpha=.35))
            ax.add_collection(LineCollection(segments[intact, :, :2], colors=colors[intact], linewidths=1.4 if is_ref else .8))
        represented = sum(m["target"].get("member_count", 1) for m in models)
        refs = sum(m["target"].get("reference_count", 0) for m in models)
        others = [m["rmsd"] for m in models if not m["anchor"]]
        rmsd = f"{np.median(others):.2f}" if others else "—"
        ax.set_title(f"{allele} · n={len(models)} models / {represented} records\n"
                     f"References: n={refs} · median fit RMSD={rmsd} Å", fontsize=10, pad=8)
        center = (all_coords.min(0) + all_coords.max(0)) / 2
        extent = np.maximum(np.ptp(all_coords, axis=0), 1) / settings.get("panel_fill", .90)
        ax.set_xlim(center[0]-extent[0]/2, center[0]+extent[0]/2)
        ax.set_ylim(center[1]-extent[1]/2, center[1]+extent[1]/2)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
    for panel in range(len(alleles), nrows * 3):
        ax = fig.add_subplot(nrows, 3, panel + 1)
        ax.axis("off")
        ax.text(.5, .5, "Aa1 has no HD1 model" if locus == "Aa" and hd == "HD1" else "", ha="center", color=".4")
    total = sum(map(len, groups.values()))
    unit = 'gene slots' if locus == 'Ab' else 'alleles'
    fig.suptitle(f"{hd if locus == 'Ab' else locus+' '+hd}: N-terminus through homeodomain · n={len(alleles)} {unit}, {total} models\n"
                 f"SAE F{feature_id}: N-terminal regulatory regions of homeobox transcription factors", fontsize=15, y=.985)
    cax = fig.add_axes([.30, .075, .4, .014])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                 label="SAE activation / UniRef90 maximum × IDF (shared scale)")
    style = ("P-SEA cartoons: helix ribbons, strand arrows, coil tubes; pale = low pLDDT." if cartoon else
             "Cα backbone traces; thicker outlined traces = references; faint = low pLDDT.")
    fig.text(.5, .018, style + " Each panel auto-scaled; spatial scales differ.\n"
             "Fit: sequence-matched " + fit_label + " residues with both pLDDT ≥ " + str(settings["min_plddt"]) +
             ". SAE colouring is exploratory—not confirmed function.", ha="center", fontsize=9)
    fig.subplots_adjust(left=.01, right=.99, top=.91, bottom=.13, hspace=.10, wspace=.01)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=settings["dpi"], facecolor="white")
    plt.close(fig)


def render(manifest_path, config_path=None):
    manifest = load_manifest(manifest_path, verify_code=False)
    config = load_config(config_path, manifest["config"].get("run", {}).get("name")) if config_path else manifest["config"]
    settings = config.get("visualization")
    if not settings or not settings["enabled"]:
        raise ValueError("Enable visualization in YAML, or supply --config for an existing run")
    if manifest["config"].get("run", {}).get("mode") == "multimer":
        raise ValueError("Allele overlays require monomers")
    root = run_root(manifest)
    dictionary, idf, maximum = feature_dictionary(manifest["config"]["sae"])
    feature = settings["feature_id"]
    annotation_path = Path(settings["annotations_tsv"])
    annotations = defaultdict(list)
    for row in read_tsv(annotation_path):
        annotations[row["protein_id"]].append(row)
    evidence = {"manifest_sha256": file_sha(manifest_path), "annotations_sha256": file_sha(annotation_path),
                "settings": settings, "feature": {"feature_id": feature,
                    "summary": str(dictionary[feature]["summary"]), "category": str(dictionary[feature]["category"]),
                    "uniref90_idf": float(idf[feature]), "uniref90_max_activation": float(maximum[feature])},
                "code_sha256": file_sha(__file__), "cartoon_code_sha256": file_sha(Path(__file__).with_name("cartoon.py")),
                "rendering_versions": {name: version(name) for name in
                    (("matplotlib", "numpy", "scipy", "biotite") if settings.get("representation") == "cartoon"
                     else ("matplotlib", "numpy", "scipy"))}}
    output = root / "visualization" / digest(evidence)[:16]
    with lock(root / "locks/visualization.lock"):
        groups = defaultdict(list)
        inputs = []
        for target in manifest["targets"]:
            if target["sublocus"] not in settings["subloci"]:
                continue
            directory = target_directory(root, target)
            selection = json.loads((directory / "selection.json").read_text())
            sample = directory / f"seed_{selection['seed']}"
            if not valid_sample(sample, sample_fingerprint(manifest, target, selection["seed"])):
                raise ValueError(f"Invalid selected sample: {target['protein_id']}")
            cif = selected_path(root, target)
            if file_sha(cif) != selection["selected_cif_sha256"]:
                raise ValueError("Selected model checksum mismatch")
            sequence, ca, plddt = read_structure(cif.read_text())
            if sequence != target["sequence"]:
                raise ValueError("Structure/sequence mismatch")
            start, end = boundary(target, annotations)
            cache = directory / "sae/activations.npz"
            provenance = json.loads((cache.parent / "provenance.json").read_text())
            if file_sha(cache) != provenance["sha256"] or provenance["sequence_sha256"] != target["sequence_sha256"]:
                raise ValueError("Invalid SAE cache")
            with np.load(cache, allow_pickle=False) as data:
                if len(data["feature_ids"]) != len(sequence):
                    raise ValueError("SAE residue count mismatch")
                activation = np.where(data["feature_ids"] == feature, data["normalized"], 0).sum(1)[:end]
            slot = target["hd_gene"] if target["sublocus"] == "Ab" else target["hd_type"]
            groups[(target["sublocus"], slot, target["allele"])].append(
                {"target": target, "ca": ca, "plddt": plddt, "bounds": (start, end), "activation": activation,
                 "sse": secondary_structure(ca) if settings.get("representation") == "cartoon" else None})
            inputs.append({"protein_id": target["protein_id"], "model_sha256": file_sha(cif),
                           "activation_sha256": provenance["sha256"]})
        if not groups:
            raise ValueError("No selected models")
        tables, fits, windows = [], [], []
        for key, models in sorted(groups.items()):
            anchor = min(models, key=lambda m: (not bool(m["target"].get("reference_count")),
                         -float(np.mean(m["plddt"][slice(*fit_bounds(m, settings.get("fit_region", "hd")))])), m["target"]["protein_id"]))
            # Deterministic per-allele camera orientation; all models share its transform.
            anchor_coords = anchor["ca"][:anchor["bounds"][1]]
            center = anchor_coords.mean(0)
            _, _, camera = np.linalg.svd(anchor_coords - center, full_matrices=False)
            for axis in range(3):
                if camera[axis, np.argmax(abs(camera[axis]))] < 0:
                    camera[axis] *= -1
            if np.linalg.det(camera) < 0:
                camera[-1] *= -1
            for model in models:
                coords, rmsd, i, j = fit_model(model, anchor, settings)
                model.update(display=(coords - center) @ camera.T, rmsd=rmsd, anchor=model is anchor)
                target = model["target"]
                if model is not anchor:
                    windows.extend(window_profile(model, anchor, coords, key))
                hs, he = model["bounds"]
                ast, aend = anchor["bounds"]
                hi, hj = residue_pairs(target["sequence"][hs:he], anchor["target"]["sequence"][ast:aend])
                hi, hj = hi + hs, hj + ast
                confident = (model["plddt"][hi] >= settings["min_plddt"]) & (anchor["plddt"][hj] >= settings["min_plddt"])
                hd_error = np.linalg.norm(coords[hi[confident]] - anchor["ca"][hj[confident]], axis=1)
                tables.append({"protein_id": target["protein_id"], "allele": key[2], "hd_type": target["hd_type"], "slot": key[1],
                               "display_start": 1, "display_end": model["bounds"][1],
                               "hd_start": model["bounds"][0]+1, "fit_region": settings.get("fit_region", "hd"),
                               "fit_positions": len(i), "fit_rmsd_A": rmsd,
                               "hd_rmsd_after_fit_A": float(np.sqrt(np.mean(hd_error**2))) if len(hd_error) else "",
                               "anchor_id": anchor["target"]["protein_id"], "member_count": target.get("member_count",1),
                               "peak_feature_activation": float(model["activation"].max())})
                fits.extend({"protein_id": target["protein_id"], "position": int(a)+1,
                             "anchor_position": int(b)+1} for a,b in zip(i,j))
        vmax = max(float(m["activation"].max()) for models in groups.values() for m in models) or 1.0
        pages = defaultdict(dict)
        for (locus,slot,allele), models in groups.items():
            page, panel = (allele,slot.replace('_','.')) if locus == 'Ab' else (slot,allele)
            pages[locus,page][panel] = models
        for (locus,page), panels in sorted(pages.items()):
            draw(panels, page, locus, vmax, feature,
                 output / "overlays" / f"{locus}_{page}_allele_overlays.png", settings)
        plot_windows(groups, windows, output / "rmsd_shifts", settings)
        write_tsv(output / "tables/models.tsv", tables, list(tables[0]))
        write_tsv(output / "tables/fit_positions.tsv", fits, list(fits[0]))
        save_json(output / "summary.json", {**evidence, "inputs": inputs, "models": len(tables),
                  "activation_vmax": vmax, "groups": len(groups), "complete": True})
        save_json(root / "visualization/latest.json", {"directory": str(output), "complete": True})
    print(output)
    return output


def window_profile(model, anchor, coords, key):
    """Compare the same aligned pairs before and after a local rigid refit."""
    length = anchor['bounds'][1]
    i,j = residue_pairs(model['target']['sequence'][:len(coords)],anchor['target']['sequence'][:length])
    for start in range(0,length-19,5):
        keep = (j >= start) & (j < start+20)
        a,b = i[keep],j[keep]
        row = dict(locus=key[0],slot=key[1],allele=key[2],protein=model['target']['protein_id'],
                   anchor=anchor['target']['protein_id'],start=start+1,end=start+20,pairs=len(a),
                   global_A=np.nan,local_A=np.nan,mean_plddt=np.nan)
        if len(a)>=16:
            fixed = anchor['ca'][b]
            row.update(global_A=float(np.sqrt(np.mean(np.sum((coords[a]-fixed)**2,axis=1)))),
                       local_A=rigid_fit(coords[a],fixed)[2],mean_plddt=float(model['plddt'][a].mean()))
        yield row


def plot_windows(groups, rows, folder, settings):
    folder.mkdir(parents=True,exist_ok=True)
    fields = 'locus slot allele protein anchor start end pairs global_A local_A mean_plddt'.split()
    write_tsv(folder/'windows.tsv',rows,fields)
    by_group = defaultdict(lambda:defaultdict(list))
    for row in rows:
        by_group[row['locus'],row['slot'],row['allele']][row['protein']].append(row)
    for locus,hd in sorted({(l,s[:3]) for l,s,a in groups}):
        keys=sorted(k for k in groups if k[0]==locus and k[1][:3]==hd)
        for offset in range(0,len(keys),9):
            page=keys[offset:offset+9]
            fig,axes=plt.subplots((len(page)+2)//3,3,squeeze=False,figsize=(15,3.3*((len(page)+2)//3)+1),layout='constrained')
            for ax,key in zip(axes.flat,page):
                profiles=by_group[key]
                for series in profiles.values():
                    x=[r['start']+9.5 for r in series]
                    for metric,color in [('global_A','#0072B2'),('local_A','#D55E00')]:
                        ax.plot(x,[r[metric] for r in series],color=color,alpha=.48,lw=1)
                anchor=next(m for m in groups[key] if m['anchor'])
                ax.axvline(anchor['bounds'][0]+1,color='.4',ls=':')
                ax.set(title=f'{key[2]} {key[1]} · n={len(groups[key])} models',xlabel='Window centre (anchor residue)',ylabel='Cα RMSD (Å)',ylim=(0,None))
                if not profiles: ax.text(.5,.5,'Anchor only',transform=ax.transAxes,ha='center')
            for ax in list(axes.flat)[len(page):]: ax.remove()
            fig.suptitle(f'{locus} {hd} · 20-residue windows, step 5 · dotted line = HD start\nBlue: after fragment fit     Orange: after local fit     Each line compares one model with its anchor')
            fig.savefig(folder/f'{locus}_{hd}_{offset//9+1:02}.png',dpi=settings['dpi'])
            plt.close(fig)
