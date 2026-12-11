import iduedu as ie
import pyproj
import shapely
from blocksnet.utils.validation import GdfSchema

WEIGHT_KEY = "time_min"


class TerritorySchema(GdfSchema):
    @classmethod
    def _geometry_types(cls):
        return {shapely.Polygon, shapely.MultiPolygon}


def _validate_crs(graph: ie.UrbanGraph) -> None:
    nodes_crs = graph.nodes_gdf.crs
    edges_crs = graph.edges_gdf.crs

    if nodes_crs is None or edges_crs is None:
        raise ValueError("Both nodes_gdf and edges_gdf must have a defined CRS")

    if nodes_crs != edges_crs:
        raise ValueError("nodes_gdf and edges_gdf must have the same CRS")

    try:
        pyproj.CRS(nodes_crs)
    except pyproj.exceptions.CRSError as exc:
        raise ValueError(f"Invalid CRS in UrbanGraph: {nodes_crs}") from exc


def _validate_nodes(graph: ie.UrbanGraph) -> None:
    nodes = graph.nodes_gdf
    if nodes.empty:
        raise ValueError("nodes_gdf must not be empty")

    if "geometry" not in nodes.columns or nodes.geometry.isna().any():
        raise ValueError("nodes_gdf must contain valid non-null geometries")


def _validate_edges(graph: ie.UrbanGraph, weight_key: str) -> None:
    edges = graph.edges_gdf
    if weight_key not in edges.columns:
        raise ValueError(f"Column '{weight_key}' is missing in edges_gdf")
    if edges[weight_key].isna().any():
        raise ValueError(f"Column '{weight_key}' in edges_gdf must not contain NaN values")

def validate_accessibility_graph(graph: ie.UrbanGraph, weight_key: str = WEIGHT_KEY) -> None:
    if not isinstance(graph, ie.UrbanGraph):
        raise ValueError("Graph must be provided as an instance of ie.UrbanGraph")
    _validate_crs(graph)
    _validate_nodes(graph)
    _validate_edges(graph, weight_key)