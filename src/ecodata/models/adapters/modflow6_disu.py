"""DISU connectivity from stacked polygonal cells, with per-layer refinement."""
import numpy as np
from shapely import STRtree, coverage_is_valid, union_all

from .modflow6_domain import require


def topology(ds, polygons, geometry):
    layers = ds.get("node_layer")
    require(layers is not None and layers.dims==("node",) and layers.dtype.kind in "iu",
            "DISU 需要整型 node_layer(node)")
    levels = layers.values.astype(int)
    require(levels[0]==0 and np.isin(np.diff(levels),[0,1]).all(),
            "node_layer 必须从 0 连续分层，自上向下排列")
    for name in ("top","bottom"):
        require(name in ds and ds[name].dims==("node",) and ds[name].attrs.get("units")=="m",
                f"DISU 需要 {name}(node)，单位 m")
    top,bot = ds.top.values,ds.bottom.values
    require(np.isfinite(top).all() and np.isfinite(bot).all() and np.all(top>bot),"DISU 层厚非正")
    links = [{} for _ in polygons]
    extent = None
    previous = []
    for lev in range(levels[-1]+1):
        indices = np.flatnonzero(levels==lev)
        faces = [polygons[i] for i in indices]
        outline = union_all(faces)
        require(coverage_is_valid(faces) and outline.geom_type=="Polygon",
                f"DISU 第 {lev+1} 层多边形重叠、孤立或共享边不匹配")
        require(extent is None or extent.equals(outline), "DISU 各层覆盖范围必须相同")
        extent = outline
        tree = STRtree(faces)
        for i in indices:
            a = polygons[i]
            for j in indices[tree.query(a)]:
                if j<=i:
                    continue
                b = polygons[j]
                edge = a.intersection(b)
                if edge.length==0:
                    continue
                require(edge.geom_type=="LineString" and len(edge.coords)==2,
                        f"DISU 单元 {i} 与 {j} 必须共享一条直边")
                require(min(top[i],top[j])>max(bot[i],bot[j]),"水平相邻单元没有竖向交叠")
                p,q = np.asarray(edge.coords)
                dx,dy = (q-p)/edge.length
                normal = np.array([dy,-dx])
                left = np.dot(normal,p-np.array(a.centroid.coords[0]))
                right = np.dot(normal,p-np.array(b.centroid.coords[0]))
                require(left*right<0, "水平连接的质心须位于公共边两侧")
                angle = float(np.degrees(np.arctan2(*(np.sign(left)*normal)[::-1]))%360)
                links[i][j] = (1,abs(left),edge.length,angle)
                links[j][i] = (1,abs(right),edge.length,(angle+180)%360)
        for i in previous:
            for j in indices[tree.query(polygons[i])]:
                area = polygons[i].intersection(polygons[j]).area
                if area>0:
                    require(np.isclose(bot[i],top[j],rtol=0,atol=1e-9),"DISU 垂向相邻层面不连续")
                    links[i][j] = (0,(top[i]-bot[i])/2,area,0.)
                    links[j][i] = (0,(top[j]-bot[j])/2,area,0.)
        previous = indices
    ja,terms = [],[]
    for i,neighbors in enumerate(links):
        ja.append(i)
        terms.append((0,0.,0.,0.))
        for j in sorted(neighbors):
            ja.append(int(j))
            terms.append(neighbors[j])
    ihc,cl12,hwva,angle = zip(*terms)
    return dict(**geometry,nodes=len(links),nja=len(ja),iac=[len(v)+1 for v in links],
                ja=ja,ihc=list(ihc),cl12=list(cl12),hwva=list(hwva),angldegx=list(angle),
                area=[poly.area for poly in polygons])
