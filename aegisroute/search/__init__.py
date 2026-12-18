"""Search subpackage exposing BFS, DFS, IDS, UCS, A*, SearchResult, and SearchEngine."""

from aegisroute.search.astar import calculate_heuristic, search_astar
from aegisroute.search.bfs import search_bfs
from aegisroute.search.dfs import search_dfs
from aegisroute.search.engine import SearchEngine
from aegisroute.search.ids import depth_limited_search, search_ids
from aegisroute.search.result import DepthLimitedOutcome, SearchNode, SearchResult
from aegisroute.search.ucs import search_ucs

__all__ = [
    "SearchResult",
    "SearchNode",
    "DepthLimitedOutcome",
    "SearchEngine",
    "search_bfs",
    "search_dfs",
    "search_ids",
    "depth_limited_search",
    "search_ucs",
    "search_astar",
    "calculate_heuristic",
]
