import copy
import dgl
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl.function as fn

# 假设EOS是一个很小的常量，用于数值稳定性
EOS = 1e-8


# GCN for evaluation.
class GCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, dropout, dropout_adj, sparse):
        super(GCN, self).__init__()
        self.layers = nn.ModuleList()

        if sparse:
            self.layers.append(GCNConv_dgl(in_channels, hidden_channels))
            for _ in range(num_layers - 2):
                self.layers.append(GCNConv_dgl(hidden_channels, hidden_channels))
            self.layers.append(GCNConv_dgl(hidden_channels, out_channels))
        else:
            self.layers.append(GCNConv_dgl(in_channels, hidden_channels))
            for i in range(num_layers - 2):
                self.layers.append(GCNConv_dgl(hidden_channels, hidden_channels))
            self.layers.append(GCNConv_dgl(hidden_channels, out_channels))
        self.dropout = dropout
        self.dropout_adj = nn.Dropout(p=dropout_adj)
        self.sparse = sparse

    def forward(self, g, x=None):
        """
        输入:
            g: DGL图，包含节点特征和边权重
            x: 可选的节点特征，如果为None则使用g.ndata['feat']
        """
        if x is None:
            x = g.ndata['feat']

        # 处理边权重dropout
        if self.sparse:
            g.edata['w'] = self.dropout_adj(g.edata['w'])
        # 密集模式下不需要处理，因为Adj在初始化时已固定

        for i, conv in enumerate(self.layers[:-1]):
            x = conv(x, g) if self.sparse else conv(x, g.edata['w'] if hasattr(g, 'edata') and 'w' in g.edata else None)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.layers[-1](x, g) if self.sparse else self.layers[-1](x, g.edata['w'] if hasattr(g,
                                                                                                 'edata') and 'w' in g.edata else None)
        return x


class GCNConv_dense(nn.Module):
    def __init__(self, input_size, output_size):
        super(GCNConv_dense, self).__init__()
        self.linear = nn.Linear(input_size, output_size)

    def init_para(self):
        self.linear.reset_parameters()

    def forward(self, input, A=None, sparse=False):
        hidden = self.linear(input)
        if A is not None:
            if sparse:
                output = torch.sparse.mm(A, hidden)
            else:
                output = torch.matmul(A, hidden)
            return output
        else:
            return hidden  # 如果没有提供A，则只返回线性变换结果


class GCNConv_dgl(nn.Module):
    def __init__(self, input_size, output_size):
        super(GCNConv_dgl, self).__init__()
        self.linear = nn.Linear(input_size, output_size)

    def forward(self, x, g, edge_weight=None):
        with g.local_scope():
            # 线性变换
            h = self.linear(x)
            # 设置节点特征
            g.ndata['h'] = h
            # 定义边权重（如果没有提供，则默认为1.0）
            if edge_weight is None:
                edge_weight = torch.ones(g.num_edges(), device=h.device)
            g.edata['w'] = edge_weight
            # 消息传递：将源节点的特征乘以边权重
            g.update_all(fn.u_mul_e('h', 'w', 'm'), fn.sum(msg='m', out='h'))
            return g.ndata['h']


class GraphEncoder(nn.Module):
    def __init__(self, nlayers, in_dim, hidden_dim, emb_dim, dropout, sparse, pooling_type=None):
        super(GraphEncoder, self).__init__()
        self.dropout = dropout
        self.gnn_encoder_layers = nn.ModuleList()
        self.act = nn.ReLU()
        self.in_dim = in_dim
        self.pooling_type = pooling_type  # 新增：池化类型参数

        # GCN层定义（保持不变）
        if sparse:
            self.gnn_encoder_layers.append(GCNConv_dgl(self.in_dim, hidden_dim))
            for _ in range(nlayers - 2):
                self.gnn_encoder_layers.append(GCNConv_dgl(hidden_dim, hidden_dim))
            self.gnn_encoder_layers.append(GCNConv_dgl(hidden_dim, emb_dim))
        else:
            self.gnn_encoder_layers.append(GCNConv_dgl(self.in_dim, hidden_dim))
            for _ in range(nlayers - 2):
                self.gnn_encoder_layers.append(GCNConv_dgl(hidden_dim, hidden_dim))
            self.gnn_encoder_layers.append(GCNConv_dgl(hidden_dim, emb_dim))
        self.sparse = sparse


    def forward(self, g):
        """
        输入:
            g: DGL图或批量DGL图，节点特征存储在g.ndata['feat']
        """
        # num_nodes = g.num_nodes()  # 获取图的节点总数
        # 生成全1向量（或全0/随机固定向量），确保节点特征无区分性
        # x = torch.ones((num_nodes, self.in_dim), device=g.device)  # 维度：[num_nodes, in_dim]，与第一层输入匹配

        # GNN编码（保持不变）
        x = g.ndata['feat']
        x = F.dropout(x, p=self.dropout, training=self.training)

        for conv in self.gnn_encoder_layers[:-1]:
            x = conv(x, g)
            x = self.act(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.gnn_encoder_layers[-1](x, g)

        return x


class GCL(nn.Module):
    def __init__(self, nlayers, in_dim, hidden_dim, emb_dim, proj_dim, dropout, sparse, num_g):
        super(GCL, self).__init__()

        self.num_g = num_g
        self.encoder = GraphEncoder(nlayers, in_dim, hidden_dim, emb_dim, dropout, sparse, pooling_type='attention')

        self.proj_s = nn.ModuleList([nn.Sequential(
            nn.Linear((60) * 64, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512,512)
        ) for _ in range(self.num_g)])

        self.proj_u = nn.ModuleList([nn.Sequential(
            nn.Linear((60) * 64, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512,512)
        ) for _ in range(self.num_g)])

        self.proj_f = nn.ModuleList([nn.Sequential(
            nn.Linear((60) * 64, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512,512)
        ) for _ in range(self.num_g)])

    def forward(self, g_list):
        """
        输入:
            g_list: 可以是DGL图列表，也可以是单个批处理图
        """
        # 判断输入是批处理图还是图列表
        if isinstance(g_list, dgl.DGLGraph) and g_list.batch_size > 1:
            # 处理批处理图
            return self.forward_batched_graph(g_list)
        elif isinstance(g_list, dgl.DGLGraph):
            # 处理单个图
            embedding = self.encoder(g_list)
            return F.normalize(embedding, dim=1, p=2)
        else:
            # 处理图列表
            embeddings = []
            for g in g_list:
                embedding = self.encoder(g)
                embeddings.append(F.normalize(embedding, dim=1, p=2))
            return embeddings

    def forward_batched_graph(self, batched_graph):
        """处理批处理图的前向传播"""
        # 使用编码器处理批处理图（将所有节点一起处理）
        all_node_embeddings = self.encoder(batched_graph)
        all_node_embeddings = F.normalize(all_node_embeddings, dim=1, p=2)

        # 根据原始图的节点数分割嵌入
        num_nodes_per_graph = batched_graph.batch_num_nodes()

        # 为每个图提取对应的节点嵌入
        split_embeddings = []
        start_idx = 0

        for n_nodes in num_nodes_per_graph:
            end_idx = start_idx + n_nodes
            graph_emb = all_node_embeddings[start_idx:end_idx]
            split_embeddings.append(graph_emb)
            start_idx = end_idx

        return split_embeddings

    def cal_loss(self, z_specific_adjs, z_aug_adjs, z_fused_adj):
        """
        计算对比学习损失
        输入:
            z_specific_adjs: 特定图的嵌入列表
            z_aug_adjs: 增强图的嵌入列表
            z_fused_adj: 融合图的嵌入
        """
        batch_size, _ = z_fused_adj.size()
        pos_eye = torch.eye(batch_size).to(z_fused_adj.device)
        z_proj_s = [self.proj_s[i](z_specific_adjs[i]) for i in range(self.num_g)]
        z_proj_u = [self.proj_u[i](z_aug_adjs[i]) for i in range(self.num_g)]

        loss_smi = 0
        cnt = 0
        for i in range(self.num_g):
            for j in range(i + 1, self.num_g):
                loss_smi += calc_lower_bound(z_proj_s[i], z_proj_s[j], pos_eye)
                cnt += 1
        loss_smi = loss_smi / cnt

        loss_fused = 0
        loss_umi = 0

        for i in range(self.num_g):
            loss_fused += calc_lower_bound(self.proj_f[i](z_fused_adj), z_proj_s[i], pos_eye)
            loss_umi += calc_lower_bound(z_proj_s[i], z_proj_u[i], pos_eye)

        loss_fused = loss_fused / self.num_g
        # loss_umi = loss_umi / self.num_g
        loss = loss_fused + loss_smi

        return loss


# def AGG(h_list, adjs_o, nlayer, sparse=False):
#     """
#     聚合函数，对特征进行多次邻接矩阵乘法
#     输入:
#         h_list: 特征列表
#         adjs_o: 邻接矩阵列表（可以是DGL图或密集矩阵）
#         nlayer: 聚合层数
#         sparse: 是否使用稀疏矩阵
#     """
#     f_list = []
#     for i in range(len(adjs_o)):
#         z = h_list[i]
#         adj = adjs_o[i]
#
#         if isinstance(adj, dgl.DGLGraph):
#             # 如果是DGL图，使用图操作进行聚合
#             for _ in range(nlayer):
#                 with adj.local_scope():
#                     adj.ndata['h'] = z
#                     adj.update_all(nn.u_mul_e('h', 'w', 'm'), nn.sum(msg='m', out='h'))
#                     z = adj.ndata['h']
#         else:
#             # 如果是矩阵，使用矩阵乘法
#             for _ in range(nlayer):
#                 if sparse:
#                     z = torch.sparse.mm(adj, z)
#                 else:
#                     z = torch.matmul(adj, z)
#
#         z = F.normalize(z, dim=1, p=2)
#         f_list.append(z)
#
#     return f_list


def sim_con(z1, z2, temperature):
    z1_norm = torch.norm(z1, dim=-1, keepdim=True)
    z2_norm = torch.norm(z2, dim=-1, keepdim=True)
    dot_numerator = torch.mm(z1, z2.t())
    dot_denominator = torch.mm(z1_norm, z2_norm.t()) + EOS
    sim_matrix = dot_numerator / dot_denominator / temperature
    return sim_matrix


def calc_lower_bound(z_1, z_2, pos, temperature=0.2):
    matrix_1 = torch.exp(sim_con(z_1, z_2, temperature))
    matrix_2 = matrix_1.t()

    matrix_1 = matrix_1 / (torch.sum(matrix_1, dim=1).view(-1, 1) + EOS)
    lori_1 = -torch.log(matrix_1.mul(pos).sum(dim=-1)).mean()

    matrix_2 = matrix_2 / (torch.sum(matrix_2, dim=1).view(-1, 1) + EOS)
    lori_2 = -torch.log(matrix_2.mul(pos).sum(dim=-1)).mean()

    return (lori_1 + lori_2) / 2


def calc_upper_bound(z_1, z_2, pos, temperature=0.2):
    matrix_1 = sim_con(z_1, z_2, temperature)
    loss = matrix_1.mul(pos).sum(dim=-1).mean() - matrix_1.mean()

    return loss


def sce_loss(x, y, beta=1):
    x = F.normalize(x, p=2, dim=-1)
    y = F.normalize(y, p=2, dim=-1)

    loss = (1 - (x * y).sum(dim=-1)).pow_(beta)

    loss = loss.mean()
    return loss