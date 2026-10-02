from typing import Callable

import torch
from torch_geometric.data import Data


from graph_grip.trip import generate_trip

class TRIPTransform:
    def __init__(self, k_range: int, sampler_and_function=None, final_combination=None, pre_transform=None):
        self.k_range = k_range
        self.sampler_and_function = sampler_and_function
        self.final_combination = final_combination
        self.pre_transform = pre_transform
    
    def __call__(self, data: Data) -> Data:
        return trip_pretransform(
            data=data,
            k_range=self.k_range,
            sampler_and_function=self.sampler_and_function,
            final_combination=self.final_combination,
            pre_transform=self.pre_transform
        )

def trip_pretransform(data: Data, k_range: int, sampler_and_function=None, final_combination=None, pre_transform=None) -> Data:
    """Apply TRIP transformation to the data.
    
    Replaces both node features (data.x) and targets (data.y) with TRIP outputs.
    """
    nodes = list(range(data.num_nodes))
    trip_features, trip_targets = generate_trip(
        nodes=nodes,
        edge_index=data.edge_index,
        k_range=k_range,
        sampler_and_function=sampler_and_function,
        final_combination=final_combination
    )
    trip_features = torch.tensor(trip_features.reshape(-1,1), dtype=torch.float, device=data.x.device)
    trip_targets = torch.tensor(trip_targets, dtype=torch.float)
    trip_targets = trip_targets.reshape(-1).to(device=data.y.device)
    data.x, data.y = trip_features, trip_targets
    data = Data(x=data.x, edge_index=data.edge_index, y=data.y, batch=data.batch)
    if pre_transform:
        data = pre_transform(data)
    return data
