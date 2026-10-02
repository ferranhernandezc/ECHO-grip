import torch
import networkx as nx
from utils.echo_dataset import ECHO_Dataset
from torch_geometric.data import Data
from copy import deepcopy
from utils.litmodels import LitGraphNN
from torch.autograd.functional import jacobian, hessian


def measure_long_range_interactions(model: LitGraphNN, data: Data) -> list[float]:
    data = _ensure_batch_vector(data)
    nx_graph = torch_edge_index_to_nx_graph(data.edge_index, num_nodes=data.num_nodes)

    all_dists = get_all_distances_clean(nx_graph)

    output = model(data).reshape(-1)
    if output.numel() == data.num_nodes:
        jcb = get_jacobian(model, data)
        return get_gradient_weighted_distance(jcb, all_dists)

    hess = get_hessian(model, data)
    return get_hessian_weighted_distance(hess, all_dists)

def get_gradient_weighted_distance(jcb: torch.Tensor, all_dists: list[dict[int, int]]) -> list[float]:
    node_measures = []
    for node in range(jcb.shape[0]):
        norm_term = torch.abs(jcb[node]).sum().clamp_min(1e-12)
        avg_dist = sum(
            [torch.abs(jcb[node, node2, :]).sum() * all_dists[node][node2] for node2 in range(jcb.shape[0]) if node2 in all_dists[node]]
        )
        node_measures.append((avg_dist / norm_term).item())
    return node_measures

def get_hessian_weighted_distance(hess: torch.Tensor, all_dists: list[dict[int, int]]) -> list[float]:
    node_measures = []
    # hess has shape [num_nodes, num_features, num_nodes, num_features]
    # Sum over feature dimensions (1 and 3) to get [num_nodes, num_nodes] interactions
    hess_nodes = torch.abs(hess).sum(dim=(1, 3))
    
    for node in range(hess_nodes.shape[0]):
        norm_term = hess_nodes[node].sum().clamp_min(1e-12)
        avg_dist = sum(
            [hess_nodes[node, node2] * all_dists[node][node2] for node2 in range(hess_nodes.shape[0]) if node2 in all_dists[node]]
        )
        node_measures.append((avg_dist / norm_term).item())
    return node_measures

def get_jacobian(model: LitGraphNN, data: Data) -> torch.Tensor:
    aux_data = deepcopy(data)
    aux_data = _ensure_batch_vector(aux_data)

    # The key point is to redefine the model so that it only depends on x
    # So you freeze the rest and only modify x, then you may compute
    # the jacobian w.r.t the inputs
    def aux_model(x: torch.Tensor):
        aux_data.x = x
        return model(aux_data).reshape(-1)
    
    return jacobian(aux_model, data.x)

def get_hessian(model: LitGraphNN, data: Data) -> torch.Tensor:
    aux_data = deepcopy(data)
    aux_data = _ensure_batch_vector(aux_data)

    def aux_model(x: torch.Tensor):
        aux_data.x = x
        return model(aux_data).reshape(-1).sum()
    
    return hessian(aux_model, data.x)

def _ensure_batch_vector(data: Data) -> Data:
    if not hasattr(data, "batch") or data.batch is None:
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)
    return data


def get_all_distances_clean(nx_graph: nx.Graph) -> list[dict[int, int]]:
    all_dists_rough = list(nx.all_pairs_shortest_path_length(nx_graph))
    all_dists = [{} for _ in all_dists_rough]
    for ind, length_dict in all_dists_rough:
        all_dists[ind] = length_dict
    return all_dists
    

def nx_graph_to_torch_edge_index(graph: nx.Graph) -> torch.Tensor:
    edge_index = torch.zeros((2, 2*len(graph.edges)), dtype=torch.long)
    for i, (u, v) in enumerate(graph.edges):
        edge_index[0, 2*i], edge_index[1, 2*i] = u, v
        edge_index[0, 2*i+1], edge_index[1, 2*i+1] = v, u
    return edge_index

def torch_edge_index_to_nx_graph(edge_index: torch.Tensor, num_nodes: int | None = None) -> nx.Graph:
    edge_index_cpu = edge_index.detach().to("cpu")
    graph = nx.Graph()
    graph.add_edges_from(edge_index_cpu.t().tolist())
    if num_nodes is not None:
        graph.add_nodes_from(range(num_nodes))
    return graph


def sample_subgraph_data(data: Data | ECHO_Dataset , num_graphs: int) -> Data:
    sample_inds = get_subgraphs_inds(data.edge_index, num_graphs)

    new_edge_index, edge_mask = get_subsampled_edge_index(data.edge_index, sample_inds, return_mask=True)

    new_data = Data(x = data.x[sample_inds],
                    y = data.y[sample_inds],
                    edge_index=new_edge_index)
                    
    if hasattr(data, 'edge_attr') and data.edge_attr is not None:
        new_data.edge_attr = data.edge_attr[edge_mask]

    return new_data

def get_subsampled_edge_index(edge_index: torch.Tensor, sample_inds: list[int], return_mask: bool = False):

    # Initialize with -1 to avoid any silent bugs with default 0s
    sample_inds_perm = torch.full((max(sample_inds) + 1,), -1, dtype=torch.long, device=edge_index.device)
    for i, ind in enumerate(sample_inds):
        sample_inds_perm[ind] = i

    sample_inds_tensor = torch.tensor(sample_inds, device=edge_index.device)
    sampled_edges_mask = torch.isin(edge_index[0], sample_inds_tensor) & torch.isin(edge_index[1], sample_inds_tensor)

    new_edge_index = edge_index[:, sampled_edges_mask].clone()
    new_edge_index[0] = sample_inds_perm[new_edge_index[0]]
    new_edge_index[1] = sample_inds_perm[new_edge_index[1]]

    if return_mask:
        return new_edge_index, sampled_edges_mask
        
    return new_edge_index

def get_subgraphs_inds(edge_index: torch.Tensor, num_graphs: int) -> list[int]:
    graph = torch_edge_index_to_nx_graph(edge_index)
    conn_comps = list(nx.connected_components(graph))

    sample_inds = []
    for conn_comp in conn_comps[:num_graphs]:
        sample_inds += list(conn_comp)
    
    return sample_inds