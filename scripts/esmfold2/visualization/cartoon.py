"""CPU-only secondary-structure cartoons, orthographically projected.

P-SEA assigns helices/strands from actual C-alpha geometry (Biotite).
Helices are curved ribbons, strands are arrow ribbons and coils are tubes.
Interpolation is a rendering operation only: fitting uses original C-alpha atoms.
"""
import numpy as np
from matplotlib.collections import PolyCollection
from scipy.interpolate import CubicSpline


def secondary_structure(ca):
    import biotite.structure as struc
    atoms = struc.AtomArray(len(ca))
    atoms.coord = ca
    atoms.atom_name[:] = "CA"
    atoms.res_name[:] = "ALA"  # P-SEA uses geometry, not sequence identity.
    atoms.chain_id[:] = "A"
    # Prevent assignment across a broken peptide backbone.
    breaks = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ca, axis=0), axis=1) > 4.5)]
    atoms.res_id = np.arange(1, len(ca) + 1) + breaks * 10
    sse = struc.annotate_sse(atoms)
    if sse.dtype.kind in "iu":  # Biotite 2.x returns enums; 1.x returned symbols.
        sse = struc.PSeaElement.to_symbols(sse)
    return np.asarray(sse)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def geometry(coords, sse, samples=8):
    """Return quad faces and fractional residue positions, without spanning breaks."""
    faces, positions = [], []
    breaks = np.flatnonzero(np.linalg.norm(np.diff(coords, axis=0), axis=1) > 4.5) + 1
    for indices in np.split(np.arange(len(coords)), breaks):
        if len(indices) < 2:
            continue
        x = np.linspace(indices[0], indices[-1], (len(indices)-1)*samples+1)
        spline = CubicSpline(indices, coords[indices], axis=0, bc_type="natural")
        path = spline(x)
        tangent = unit(spline(x, 1))
        curvature = spline(x, 2)
        normals = unit(np.cross(tangent, curvature))
        # Stable frame for near-straight segments; prevent ribbon sign flips.
        for k in range(len(x)):
            if np.linalg.norm(normals[k]) < .5:
                basis = np.eye(3)[np.argmin(abs(tangent[k]))]
                normals[k] = unit(np.cross(tangent[k], basis))
            if k and np.dot(normals[k], normals[k-1]) < 0:
                normals[k] *= -1
        across = unit(np.cross(tangent, normals))
        nearest = np.clip(np.rint(x).astype(int), 0, len(coords)-1)
        kinds = sse[nearest]
        width = np.where(kinds == "a", 1.0, np.where(kinds == "b", 1.25, .19))
        # Terminal beta strand arrow; secondary assignment remains unchanged.
        for k in np.flatnonzero((sse == "b") & np.r_[sse[1:] != "b", True]):
            mask = (x >= k-1) & (x <= k+.5) & (kinds == "b")
            width[mask] = 2.0 * np.maximum(0.04, (k+.5-x[mask])/1.5)
        depth = np.where(np.isin(kinds, ["a", "b"]), .11, .19)
        angles = np.arange(6)*2*np.pi/6
        ring = (path[:, None, :] + normals[:, None, :] * (width[:, None]*np.cos(angles))[..., None]
                + across[:, None, :] * (depth[:, None]*np.sin(angles))[..., None])
        for side in range(6):
            nxt = (side+1) % 6
            faces.append(np.stack([ring[:-1, side], ring[1:, side], ring[1:, nxt], ring[:-1, nxt]], axis=1))
            positions.append((x[:-1]+x[1:])/2)
    if not faces:
        raise ValueError("No continuous backbone segments to render")
    return np.concatenate(faces), np.concatenate(positions)


def draw_cartoon(ax, models, norm, cmap, settings):
    faces, colors = [], []
    for model in models:
        mesh, pos = geometry(model["display"], model["sse"][:len(model["display"])])
        rgba = cmap(norm(np.interp(pos, np.arange(len(model["activation"])), model["activation"])))
        confidence = np.interp(pos, np.arange(len(model["plddt"])), model["plddt"])
        # Opaque lightening avoids transparency/depth-order artifacts in dense overlays.
        low = confidence < settings["min_plddt"]
        rgba[low, :3] = .25*rgba[low, :3] + .75
        normal = unit(np.cross(mesh[:, 1]-mesh[:, 0], mesh[:, 3]-mesh[:, 0]))
        light = np.abs(normal @ unit(np.array([-.3, .4, 1.])))
        shade = .65 + .35*light
        rgba[:, :3] *= shade[:, None]
        # A weak specular highlight keeps zero-activation dark ribbons readable.
        rgba[:, :3] = np.clip(rgba[:, :3] + .12*light[:, None]**12, 0, 1)
        faces.append(mesh)
        colors.append(rgba)
    faces, colors = np.concatenate(faces), np.concatenate(colors)
    order = np.argsort(faces[:, :, 2].mean(1), kind="stable")
    ax.add_collection(PolyCollection(faces[order, :, :2], facecolors=colors[order],
                                    edgecolors="none", linewidth=0, rasterized=True))
    return faces[:, :, :2].reshape(-1, 2)
