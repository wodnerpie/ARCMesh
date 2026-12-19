#!/usr/bin/env python3
"""W61 independent mesh auditor (copied from the W53/W52 auditor, stdlib
only; does not import ARCMesh code).

Reads binary_little_endian PLY (float32 vertices, uchar+uint32 faces),
recomputes edge incidence / winding / components / areas independently,
and compares to a native audit.json when given.
Edge-components: faces joined when they share a mesh edge (undirected
vertex pair occurring in both), NOT merely a vertex. Vertex-components:
union-find over vertices via triangle edges (matches mesh_audit.cpp).
"""
import argparse, json, math, struct, sys, time
from collections import defaultdict, Counter

def read_ply(path):
    data = open(path, 'rb').read()
    # header
    end = data.index(b'end_header\n') + len(b'end_header\n')
    header = data[:end].decode('ascii')
    props = []  # vertex props in order
    nv = nf = 0
    in_v = in_f = False
    face_count_bytes = 1
    for line in header.splitlines():
        t = line.split()
        if not t: continue
        if t[0] == 'element':
            in_v = t[1] == 'vertex'; in_f = t[1] == 'face'
            if in_v: nv = int(t[2])
            if in_f: nf = int(t[2])
        elif t[0] == 'property' and in_v:
            props.append(t[2])
        elif t[0] == 'property' and in_f:
            # property list uchar uint vertex_indices
            face_count_bytes = 1 if t[2] in ('uchar','uint8') else 4
    assert props[:3] == ['x','y','z'], props
    stride = 4*len(props)
    verts = []
    off = end
    fmt = '<' + 'f'*len(props)
    for i in range(nv):
        vals = struct.unpack_from(fmt, data, off); off += stride
        verts.append(vals)  # x y z nx ny nz conf...
    tris = []
    for i in range(nf):
        c = data[off] if face_count_bytes==1 else struct.unpack_from('<I', data, off)[0]
        off += face_count_bytes
        assert c == 3, (i, c)
        tris.append(struct.unpack_from('<III', data, off)); off += 12
    assert off == len(data), (off, len(data))
    return verts, tris, props

class DSU:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]; x = p[x]
        return x
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b: self.p[b] = a

def audit(verts, tris):
    V, F = len(verts), len(tris)
    pos = [(v[0], v[1], v[2]) for v in verts]
    repeated = 0
    edge_inc = defaultdict(list)  # (min,max) -> list of (face_idx, forward?)
    dsu_v = DSU(V)
    used = [False]*V
    areas = []
    dup_counter = Counter()
    for fi, t in enumerate(tris):
        dup_counter[tuple(sorted(t))] += 1
        if t[0]==t[1] or t[1]==t[2] or t[0]==t[2]:
            repeated += 1; areas.append(0.0); continue
        a,b,c = (pos[t[0]], pos[t[1]], pos[t[2]])
        ux,uy,uz = b[0]-a[0], b[1]-a[1], b[2]-a[2]
        vx,vy,vz = c[0]-a[0], c[1]-a[1], c[2]-a[2]
        cx,cy,cz = uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx
        areas.append(0.5*math.sqrt(cx*cx+cy*cy+cz*cz))
        for k in range(3):
            x, y = t[k], t[(k+1)%3]
            key = (x,y) if x<y else (y,x)
            edge_inc[key].append((fi, x<y))
            dsu_v.union(x,y)
            used[x] = True
    boundary = misoriented = nonmanifold = 0
    hist = Counter()
    nm_edges = []
    for key, inc in edge_inc.items():
        hist[len(inc)] += 1
        fwd = sum(1 for _,f in inc if f); bwd = len(inc)-fwd
        if len(inc) == 1: boundary += 1
        elif len(inc) == 2:
            if fwd == 2 or bwd == 2: misoriented += 1
        else:
            nonmanifold += 1
            nm_edges.append({'edge': list(key), 'incidence': len(inc),
                             'forward': fwd, 'backward': bwd,
                             'faces': [fi for fi,_ in inc],
                             'endpoints': [list(pos[key[0]]), list(pos[key[1]])]})
    # vertex components (used vertices only)
    roots = {}
    comp_faces_v = Counter()
    for i in range(V):
        if used[i]: roots.setdefault(dsu_v.find(i), []).append(i)
    for fi, t in enumerate(tris):
        if t[0]==t[1] or t[1]==t[2] or t[0]==t[2]: continue
        comp_faces_v[dsu_v.find(t[0])] += 1
    # edge components: faces joined by shared mesh edge
    dsu_f = DSU(F)
    edge_to_faces = defaultdict(list)
    for fi, t in enumerate(tris):
        if t[0]==t[1] or t[1]==t[2] or t[0]==t[2]: continue
        for k in range(3):
            x,y = t[k], t[(k+1)%3]
            edge_to_faces[(x,y) if x<y else (y,x)].append(fi)
    for key, fl in edge_to_faces.items():
        for fi in fl[1:]: dsu_f.union(fl[0], fi)
    comp_faces_e = Counter()
    for fi, t in enumerate(tris):
        if t[0]==t[1] or t[1]==t[2] or t[0]==t[2]: continue
        comp_faces_e[dsu_f.find(fi)] += 1
    # area per vertex-component and per edge-component
    comp_area_v = Counter(); comp_area_e = Counter()
    for fi, t in enumerate(tris):
        if t[0]==t[1] or t[1]==t[2] or t[0]==t[2]: continue
        comp_area_v[dsu_v.find(t[0])] += areas[fi]
        comp_area_e[dsu_f.find(fi)] += areas[fi]
    used_n = sum(used)
    euler = used_n - len(edge_inc) + (F - repeated)
    # signed volume (non-repeated only, as native)
    sv6 = 0.0
    for fi, t in enumerate(tris):
        if t[0]==t[1] or t[1]==t[2] or t[0]==t[2]: continue
        a,b,c = pos[t[0]], pos[t[1]], pos[t[2]]
        cx,cy,cz = b[1]*c[2]-b[2]*c[1], b[2]*c[0]-b[0]*c[2], b[0]*c[1]-b[1]*c[0]
        sv6 += a[0]*cx + a[1]*cy + a[2]*cz
    total_area = sum(areas)
    degenerate = sum(1 for fi,t in enumerate(tris)
                     if not (t[0]==t[1] or t[1]==t[2] or t[0]==t[2]) and areas[fi] == 0.0)
    dup_tris = sum(c-1 for c in dup_counter.values() if c > 1)
    dup_verts = sum(c-1 for c in Counter(verts).values() if c > 1)
    # pinch census: vertices where incident faces form >1 edge-component
    vert_to_edgecomps = defaultdict(set)
    for fi, t in enumerate(tris):
        if t[0]==t[1] or t[1]==t[2] or t[0]==t[2]: continue
        ec = dsu_f.find(fi)
        for x in t: vert_to_edgecomps[x].add(ec)
    pinched = [v for v, s in vert_to_edgecomps.items() if len(s) > 1]
    def frac(counter):
        m = max(counter.values()) if counter else 0
        return m, (m/F if F else 0.0)
    lv, lvf = frac(comp_faces_v); le, lef = frac(comp_faces_e)
    lav = max(comp_area_v.values()) if comp_area_v else 0.0
    lae = max(comp_area_e.values()) if comp_area_e else 0.0
    def tiny(counter):
        return {str(k): sum(1 for v in counter.values() if v <= k) for k in (1,2,8,20)}
    # incident face detail for nonmanifold edges
    for e in nm_edges:
        faces = []
        for fi in e['faces']:
            t = tris[fi]
            faces.append({'face': fi, 'tri': list(t),
                          'positions': [list(pos[i]) for i in t],
                          'area': areas[fi]})
        e['incident_faces'] = faces
        # common axis-aligned plane among the two endpoints?
        pa, pb = pos[e['edge'][0]], pos[e['edge'][1]]
        e['endpoint_delta'] = [pb[i]-pa[i] for i in range(3)]
        e['coplanar_axes'] = [ax for ax in range(3) if abs(pb[ax]-pa[ax]) < 1e-9]
        # are all incident face third vertices on ...
        thirds = []
        for fi in e['faces']:
            t = tris[fi]
            thirds.append([i for i in t if i not in e['edge']])
        e['third_vertices'] = thirds
    return {
        'vertices': V, 'triangles': F, 'edges': len(edge_inc),
        'boundary_edges': boundary, 'non_manifold_edges': nonmanifold,
        'misoriented_edges': misoriented, 'repeated_index_triangles': repeated,
        'euler_characteristic': euler, 'signed_volume': sv6/6.0,
        'incidence_histogram': {str(k): hist[k] for k in sorted(hist)},
        'vertex_components': len(comp_faces_v), 'largest_vertex_faces': lv,
        'largest_vertex_face_fraction': lvf,
        'edge_components': len(comp_faces_e), 'largest_edge_faces': le,
        'largest_edge_face_fraction': lef,
        'total_area': total_area,
        'largest_vertex_area': lav, 'largest_vertex_area_fraction': lav/total_area if total_area else 0,
        'largest_edge_area': lae, 'largest_edge_area_fraction': lae/total_area if total_area else 0,
        'components_le_vertex': tiny(comp_faces_v), 'components_le_edge': tiny(comp_faces_e),
        'faces_outside_largest_vertex': F - lv - repeated,
        'faces_outside_largest_edge': F - le - repeated,
        'degenerate_zero_area_triangles': degenerate,
        'duplicate_triangles_extra': dup_tris,
        'duplicate_vertex_records_extra': dup_verts,
        'pinched_vertices_vertex_vs_edge': len(pinched),
        'pinched_vertex_indices_sample': pinched[:20],
        'nonmanifold_edges_detail': nm_edges,
        'vertex_component_faces_sorted_desc_top10': sorted(comp_faces_v.values(), reverse=True)[:10],
        'edge_component_faces_sorted_desc_top10': sorted(comp_faces_e.values(), reverse=True)[:10],
        'area_outside_largest_vertex': total_area - lav,
    }

PARITY = [  # (python key, native audit.json key)
    ('vertices','vertices'), ('triangles','triangles'), ('edges','edges'),
    ('boundary_edges','boundary_edges'), ('non_manifold_edges','non_manifold_edges'),
    ('misoriented_edges','misoriented_edges'), ('repeated_index_triangles','repeated_index_triangles'),
    ('euler_characteristic','euler_characteristic'), ('vertex_components','components'),
    ('largest_vertex_faces','largest_component_faces'),
    ('largest_vertex_face_fraction','largest_component_face_fraction'),
    ('signed_volume','signed_volume'),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ply'); ap.add_argument('--native-audit'); ap.add_argument('--voxel-size', type=float)
    ap.add_argument('--out')
    a = ap.parse_args()
    t0 = time.time()
    verts, tris, props = read_ply(a.ply)
    r = audit(verts, tris)
    r['ply'] = a.ply; r['vertex_properties'] = props
    if a.voxel_size:
        for e in r['nonmanifold_edges_detail']:
            e['endpoint_voxel_coords'] = [[c/a.voxel_size for c in p] for p in e['endpoints']]
    parity = None
    if a.native_audit:
        nat = json.load(open(a.native_audit))
        parity = {}
        ok = True
        for pk, nk in PARITY:
            if nk not in nat: continue
            pv, nv = r[pk], nat[nk]
            match = (pv == nv) if isinstance(nv, int) else abs(pv-nv) <= max(1e-9, 1e-6*abs(nv))
            parity[nk] = {'python': pv, 'native': nv, 'match': bool(match)}
            ok = ok and match
        # components_le_8
        if 'components_le_8_faces' in nat:
            pv = r['components_le_vertex']['8']
            parity['components_le_8_faces'] = {'python': pv, 'native': nat['components_le_8_faces'], 'match': pv == nat['components_le_8_faces']}
            ok = ok and (pv == nat['components_le_8_faces'])
        parity['_all_exact_ints_match'] = bool(ok)
        r['parity_vs_native'] = parity
    r['seconds'] = time.time()-t0
    out = json.dumps(r, indent=1)
    if a.out: open(a.out,'w').write(out)
    print(out if not a.out else f"wrote {a.out} in {r['seconds']:.3f}s nonmanifold={r['non_manifold_edges']}"
          f" boundary={r['boundary_edges']} misoriented={r['misoriented_edges']}"
          f" vcomp={r['vertex_components']} ecomp={r['edge_components']}"
          f" parity_all={r.get('parity_vs_native',{}).get('_all_exact_ints_match')}")

if __name__ == '__main__':
    main()
