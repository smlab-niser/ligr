"""
GNN models: GCN, GraphSAGE, GAT, H2GCN.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch.nn import Linear
from torch_geometric.utils import add_self_loops, remove_self_loops


class GCN(nn.Module):
    """
    Graph Convolutional Network (Kipf & Welling, 2017).
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 num_layers: int = 2, dropout: float = 0.5):
        """
        Initialize GCN.

        Args:
            in_channels: Input feature dimension
            hidden_channels: Hidden dimension
            out_channels: Output dimension (number of classes)
            num_layers: Number of layers
            dropout: Dropout rate
        """
        super(GCN, self).__init__()

        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))

        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))

        self.convs.append(GCNConv(hidden_channels, out_channels))

    def forward(self, x, edge_index):
        """
        Forward pass.

        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]

        Returns:
            Log probabilities [num_nodes, out_channels]
        """
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.convs[-1](x, edge_index)
        return F.log_softmax(x, dim=1)

    def reset_parameters(self):
        """Reset all parameters."""
        for conv in self.convs:
            conv.reset_parameters()


class GraphSAGE(nn.Module):
    """
    GraphSAGE (Hamilton et al., 2017).
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 num_layers: int = 2, dropout: float = 0.5, aggregator: str = 'mean'):
        """
        Initialize GraphSAGE.

        Args:
            in_channels: Input feature dimension
            hidden_channels: Hidden dimension
            out_channels: Output dimension (number of classes)
            num_layers: Number of layers
            dropout: Dropout rate
            aggregator: Aggregation method ('mean', 'max', 'lstm')
        """
        super(GraphSAGE, self).__init__()

        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels, aggr=aggregator))

        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels, aggr=aggregator))

        self.convs.append(SAGEConv(hidden_channels, out_channels, aggr=aggregator))

    def forward(self, x, edge_index):
        """
        Forward pass.

        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]

        Returns:
            Log probabilities [num_nodes, out_channels]
        """
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.convs[-1](x, edge_index)
        return F.log_softmax(x, dim=1)

    def reset_parameters(self):
        """Reset all parameters."""
        for conv in self.convs:
            conv.reset_parameters()


class GAT(nn.Module):
    """
    Graph Attention Network (Veličković et al., 2018).
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 num_layers: int = 2, dropout: float = 0.5, heads: int = 8):
        """
        Initialize GAT.

        Args:
            in_channels: Input feature dimension
            hidden_channels: Hidden dimension per head
            out_channels: Output dimension (number of classes)
            num_layers: Number of layers
            dropout: Dropout rate
            heads: Number of attention heads
        """
        super(GAT, self).__init__()

        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()

        # First layer
        self.convs.append(GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels * heads, hidden_channels,
                                     heads=heads, dropout=dropout))

        # Output layer (single head)
        self.convs.append(GATConv(hidden_channels * heads, out_channels,
                                 heads=1, concat=False, dropout=dropout))

    def forward(self, x, edge_index):
        """
        Forward pass.

        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]

        Returns:
            Log probabilities [num_nodes, out_channels]
        """
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.convs[-1](x, edge_index)
        return F.log_softmax(x, dim=1)

    def reset_parameters(self):
        """Reset all parameters."""
        for conv in self.convs:
            conv.reset_parameters()


class H2GCN(nn.Module):
    """
    H2GCN: Higher-order Graph Convolutional Networks for Heterophily (Zhu et al., 2020).
    
    H2GCN is designed specifically for heterophilic graphs where neighbors have different labels.
    Key features:
    - Separates ego-embedding and neighbor-embedding
    - Uses 2-hop aggregation to capture structural information
    - Combines different hop embeddings
    """

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 num_layers: int = 2, dropout: float = 0.5, k: int = 2):
        """
        Initialize H2GCN.

        Args:
            in_channels: Input feature dimension
            hidden_channels: Hidden dimension
            out_channels: Output dimension (number of classes)
            num_layers: Number of layers
            dropout: Dropout rate
            k: Number of hops (default 2 for 2-hop neighborhood)
        """
        super(H2GCN, self).__init__()

        self.num_layers = num_layers
        self.dropout = dropout
        self.k = k

        # Linear layers for each layer
        self.lins = nn.ModuleList()
        self.lins.append(Linear(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.lins.append(Linear(hidden_channels, hidden_channels))
        self.lins.append(Linear(hidden_channels, out_channels))

    def forward(self, x, edge_index):
        """
        Forward pass with k-hop aggregation.

        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]

        Returns:
            Log probabilities [num_nodes, out_channels]
        """
        # Remove self-loops and add them back for normalization
        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))

        # Compute normalized adjacency for 1-hop
        edge_weight = torch.ones(edge_index.size(1), device=edge_index.device)
        edge_index_norm, edge_weight_norm = gcn_norm(
            edge_index, edge_weight, x.size(0), add_self_loops=False
        )

        # Compute 2-hop neighborhood
        adj = torch.sparse_coo_tensor(
            edge_index_norm, edge_weight_norm, (x.size(0), x.size(0))
        )
        adj_2hop = torch.sparse.mm(adj, adj.to_dense())
        adj_2hop = adj_2hop.to_sparse()

        for i, lin in enumerate(self.lins[:-1]):
            # Transform features
            x_transformed = lin(x)
            x_transformed = F.relu(x_transformed)
            x_transformed = F.dropout(x_transformed, p=self.dropout, training=self.training)

            # Aggregate from 1-hop neighbors
            x_1hop = torch.sparse.mm(adj, x_transformed)

            # Aggregate from 2-hop neighbors
            x_2hop = torch.sparse.mm(adj_2hop, x_transformed)

            # Combine: ego + 1-hop + 2-hop
            x = x_transformed + x_1hop + x_2hop

        # Final layer
        x = self.lins[-1](x)
        return F.log_softmax(x, dim=1)

    def reset_parameters(self):
        """Reset all parameters."""
        for lin in self.lins:
            lin.reset_parameters()


def create_model(model_name: str, in_channels: int, hidden_channels: int,
                out_channels: int, num_layers: int = 2, dropout: float = 0.5,
                **kwargs) -> nn.Module:
    """
    Factory function to create GNN models.

    Args:
        model_name: Name of model ('gcn', 'sage', 'gat', 'h2gcn')
        in_channels: Input feature dimension
        hidden_channels: Hidden dimension
        out_channels: Output dimension
        num_layers: Number of layers
        dropout: Dropout rate
        **kwargs: Additional model-specific arguments

    Returns:
        GNN model
    """
    model_name = model_name.lower()

    if model_name == 'gcn':
        return GCN(in_channels, hidden_channels, out_channels, num_layers, dropout)
    elif model_name in ['sage', 'graphsage']:
        return GraphSAGE(in_channels, hidden_channels, out_channels, num_layers, dropout,
                        aggregator=kwargs.get('aggregator', 'mean'))
    elif model_name == 'gat':
        return GAT(in_channels, hidden_channels, out_channels, num_layers, dropout,
                  heads=kwargs.get('heads', 8))
    elif model_name == 'h2gcn':
        return H2GCN(in_channels, hidden_channels, out_channels, num_layers, dropout,
                    k=kwargs.get('k', 2))
    else:
        raise ValueError(f"Unknown model: {model_name}")
