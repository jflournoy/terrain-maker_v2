"""
Overture Maps features (roads, buildings, water, places) for a bounding box.

Overture is worldwide and derived partly from OpenStreetMap (ODbL). Unlike the Overpass API
behind roads.get_roads, it is read straight from S3, has no rate limit, and includes route
numbers, bridge and tunnel spans, and building footprints. Needs pyarrow.
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence, Tuple

logger = logging.getLogger(__name__)

BUCKET = "overturemaps-us-west-2"


def download_overture(bbox: Tuple[float, float, float, float], theme: str, feature_type: str,
                      columns: Sequence[str], release: str, path):
    """Features whose bounding boxes touch bbox, as a pyarrow Table.

    Args:
        bbox: (south, west, north, east) in degrees.
        theme, feature_type: E.g. "transportation", "segment"; "buildings", "building".
        columns: Columns to read. "bbox" is always included; "geometry" is WKB, in lon/lat.
        release: E.g. "2026-12-16.0". Only recent releases stay online.
        path: Parquet file. Read if it exists, else written; use one per bbox and column set.

    Raises:
        RuntimeError: If the release has no features there.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from pyarrow import fs

    path = Path(path)
    if path.exists():
        return pq.read_table(path)
    net = {"proxy_options": os.environ["HTTPS_PROXY"]} if "HTTPS_PROXY" in os.environ else {}
    s3 = fs.S3FileSystem(anonymous=True, region="us-west-2", **net)
    south, west, north, east = bbox
    limits = {"xmin": (False, east), "xmax": (True, west), "ymin": (False, north), "ymax": (True, south)}

    def matching_groups(info):
        meta = pq.ParquetFile(s3.open_input_file(info.path)).metadata
        names = [meta.row_group(0).column(i).path_in_schema for i in range(meta.num_columns)]
        at = {k: names.index(f"bbox.{k}") for k in limits}
        found = []
        for g in range(meta.num_row_groups):
            stats = {k: meta.row_group(g).column(i).statistics for k, i in at.items()}
            if all(stats[k].max > v if above else stats[k].min < v for k, (above, v) in limits.items()):
                found.append((info.path, g))
        return found

    def read(job):
        file, group = job
        table = pq.ParquetFile(s3.open_input_file(file)).read_row_groups(
            [group], columns=list(dict.fromkeys([*columns, "bbox"])))
        for k, (above, v) in limits.items():
            edge = pc.struct_field(table["bbox"], k)
            table = table.filter(pc.greater(edge, v) if above else pc.less(edge, v))
        return table

    root = f"{BUCKET}/release/{release}/theme={theme}/type={feature_type}"
    logger.info(f"Reading Overture {release} {feature_type} features...")
    with ThreadPoolExecutor(16) as pool:
        groups = [g for found in pool.map(matching_groups, s3.get_file_info(fs.FileSelector(root))) for g in found]
    with ThreadPoolExecutor(6) as pool:
        parts = [t for t in pool.map(read, groups) if t.num_rows]
    if not parts:
        raise RuntimeError(f"Overture {release} has no {feature_type} features in {bbox}")
    table = pa.concat_tables(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return table
