# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from torch_geometric.utils import negative_sampling
import numpy as np
import pandas as pd
import random
import os
import sys
import warnings

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass


def _manual_auc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    n = min(len(y_true), len(y_score))
    y_true, y_score = y_true[:n], y_score[:n]

    pos_mask = y_true > 0.5
    neg_mask = ~pos_mask
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5

    pos_scores = y_score[pos_mask]
    neg_scores = y_score[neg_mask]

    all_scores = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(all_scores, kind='mergesort')
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_scores) + 1, dtype=np.float64)

    sorted_scores = all_scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            avg_rank = (i + 1 + j) / 2.0
            for k in range(i, j):
                ranks[order[k]] = avg_rank
        i = j

    sum_rank_pos = ranks[:n_pos].sum()
    auc = (sum_rank_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _manual_auprc(y_true, y_score):
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    n = min(len(y_true), len(y_score))
    y_true, y_score = y_true[:n], y_score[:n]

    y_true = (y_true > 0.5).astype(np.float64)
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return float('nan')

    order = np.argsort(-y_score, kind='mergesort')
    y_sorted = y_true[order]

    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1.0 - y_sorted)
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = tp / n_pos

    ap = 0.0
    prev_recall = 0.0
    for i in range(len(y_sorted)):
        if y_sorted[i] == 1:
            ap += precision[i] * (recall[i] - prev_recall)
            prev_recall = recall[i]
    return float(ap)


def _make_sparse_onehot_x(max_nodes, node_indices):
    if len(node_indices) == 0:
        indices = torch.empty((2, 0), dtype=torch.long)
        values = torch.empty((0,), dtype=torch.float32)
        return torch.sparse_coo_tensor(indices, values, size=(max_nodes, max_nodes)).coalesce()

    idx = torch.tensor(sorted(set(int(i) for i in node_indices)), dtype=torch.long)
    indices = torch.stack([idx, idx], dim=0)
    values = torch.ones(idx.numel(), dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, size=(max_nodes, max_nodes)).coalesce()


# ========================= 1. 快照构建 =========================
def build_snapshot_sequence_unified(edge_df, time_col='timestamp', time_bin_size='M'):
    edge_df = edge_df.copy()
    edge_df['time_bin'] = pd.to_datetime(edge_df[time_col]).dt.to_period(time_bin_size)
    all_nodes = set()
    for _, group in edge_df.groupby('time_bin', sort=True):
        all_nodes.update(group['src'].values)
        all_nodes.update(group['dst'].values)
    all_nodes = sorted(all_nodes)
    node_to_global_idx = {n: i for i, n in enumerate(all_nodes)}
    max_nodes = len(all_nodes)

    snapshots = []
    for period, group in edge_df.groupby('time_bin', sort=True):
        edges = []
        for _, row in group.iterrows():
            u = node_to_global_idx[row['src']]
            v = node_to_global_idx[row['dst']]
            if u >= max_nodes or v >= max_nodes:
                warnings.warn(f"节点索引越界: u={u}, v={v}")
                continue
            edges.append([u, v])
        if not edges:
            continue
        edge_index = torch.tensor(edges, dtype=torch.long).t()
        
        nodes_in_snapshot = set(group['src']).union(set(group['dst']))
        node_indices = [node_to_global_idx[n] for n in nodes_in_snapshot]
        x = _make_sparse_onehot_x(max_nodes, node_indices)

        data = Data(x=x, edge_index=edge_index, num_nodes=max_nodes)
        data.orig_nodes_list = list(all_nodes)
        data.time_period = str(period)
        snapshots.append(data)
    return snapshots

def build_monthly_snapshots(edge_df, time_col='timestamp'):
    edge_df = edge_df.copy()
    edge_df['__month'] = pd.to_datetime(edge_df[time_col]).dt.to_period('M')
    monthly_counts = edge_df.groupby('__month', sort=True).size()

    print("\n===== 月度快照统计（按月划分） =====")
    n_months = len(monthly_counts)
    if n_months <= 60:
        for period, cnt in monthly_counts.items():
            print(f"  {period}: {cnt} 条边")
    else:
        for period, cnt in monthly_counts.head(30).items():
            print(f"  {period}: {cnt} 条边")
        print(f"  ... 中间省略 {n_months - 60} 个月 ...")
        for period, cnt in monthly_counts.tail(30).items():
            print(f"  {period}: {cnt} 条边")
    print(f"  合计 {n_months} 个月")

    return build_snapshot_sequence_unified(edge_df, time_col=time_col, time_bin_size='M')


def build_snapshots_by_split(edge_df, num_snapshots=4, time_col='timestamp'):
    edge_df = edge_df.sort_values(time_col).reset_index(drop=True)
    total_edges = len(edge_df)
    if total_edges < num_snapshots:
        num_snapshots = total_edges
    indices = np.linspace(0, total_edges, num_snapshots + 1, dtype=int)
    all_nodes = sorted(set(edge_df['src']).union(set(edge_df['dst'])))
    node_to_global_idx = {n: i for i, n in enumerate(all_nodes)}
    max_nodes = len(all_nodes)
    snapshots = []
    for i in range(num_snapshots):
        start, end = indices[i], indices[i + 1]
        if start >= end:
            continue
        group = edge_df.iloc[start:end]
        edges = []
        for _, row in group.iterrows():
            u = node_to_global_idx[row['src']]
            v = node_to_global_idx[row['dst']]
            if u >= max_nodes or v >= max_nodes:
                continue
            edges.append([u, v])
        if not edges:
            continue
        edge_index = torch.tensor(edges, dtype=torch.long).t()
        
        nodes_in_snapshot = set(group['src']).union(set(group['dst']))
        node_indices = [node_to_global_idx[n] for n in nodes_in_snapshot]
        x = _make_sparse_onehot_x(max_nodes, node_indices)

        data = Data(x=x, edge_index=edge_index, num_nodes=max_nodes)
        data.orig_nodes_list = list(all_nodes)
        data.time_period = f"split_{i+1}"
        snapshots.append(data)
    return snapshots


# ========================= 2. 数据集  =========================
def build_train_test_dataset(snapshots, window=3):
    T = len(snapshots)
    if T <= window + 1:
        raise ValueError(f"快照数量不足: 需要 ≥ {window+2}, 当前 {T}")

    train_samples = []
    for t in range(window, T - 1):
        history = snapshots[t - window:t]
        target = snapshots[t]
        pos_edges = target.edge_index.t().numpy()
        
        if len(pos_edges) > 0:
            neg_edges = negative_sampling(
                target.edge_index, target.num_nodes,
                num_neg_samples=len(pos_edges)
            ).t().numpy()
            neg_edges = neg_edges[
                (neg_edges[:, 0] < target.num_nodes) & (neg_edges[:, 1] < target.num_nodes)
            ]
        else:
            neg_edges = np.empty((0, 2), dtype=np.int64)
            
        all_edges, all_labels = [], []
        for e in pos_edges:
            all_edges.append(e)
            all_labels.append(1)
        for e in neg_edges:
            all_edges.append(e)
            all_labels.append(0)
            
        if len(all_edges) > 0:
            train_samples.append((history, np.array(all_edges, dtype=np.int64), np.array(all_labels, dtype=np.float32)))

    test_history = snapshots[T - window:T]
    target = snapshots[T - 1]
    pos_e = target.edge_index.t().numpy()
    test_samples = []
    if len(pos_e) > 0:
        neg_e = negative_sampling(
            target.edge_index, target.num_nodes, num_neg_samples=len(pos_e)
        ).t().numpy()
        neg_e = neg_e[(neg_e[:, 0] < target.num_nodes) & (neg_e[:, 1] < target.num_nodes)]
    else:
        neg_e = np.empty((0, 2), dtype=np.int64)
        
    all_edges_t, all_labels_t = [], []
    for e in pos_e:
        all_edges_t.append(e)
        all_labels_t.append(1)
    for e in neg_e:
        all_edges_t.append(e)
        all_labels_t.append(0)
        
    if len(all_edges_t) > 0:
        test_samples.append((test_history, np.array(all_edges_t, dtype=np.int64), np.array(all_labels_t, dtype=np.float32)))

    class _DS(Dataset):
        def __init__(self, s):
            self.samples = s

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, i):
            history, edges, labels = self.samples[i]
            edges_t = torch.tensor(edges, dtype=torch.long)
            labels_t = torch.tensor(labels, dtype=torch.float)
            return history, edges_t, labels_t

    return _DS(train_samples), _DS(test_samples)


# ========================= 3. 模型定义 =========================
class GCNEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        if x.is_sparse:
            x = x.to_dense()
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)


class DynamicModel(nn.Module):
    def __init__(self, node_feat_dim, gcn_hidden, gcn_out, lstm_hidden, mlp_hidden):
        super().__init__()
        self.gcn = GCNEncoder(node_feat_dim, gcn_hidden, gcn_out)
        self.lstm = nn.LSTM(gcn_out, lstm_hidden, batch_first=True)
        self.attn_w = nn.Parameter(torch.randn(gcn_out + lstm_hidden, 1))
        self.mlp = nn.Sequential(
            nn.Linear(gcn_out + lstm_hidden, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, 1),
            nn.Sigmoid()
        )

    def forward(self, history_snapshots, edges):
        struct_embs = [self.gcn(d) for d in history_snapshots]
        seq = torch.stack(struct_embs, dim=1)
        lstm_out, _ = self.lstm(seq)
        temporal_emb = lstm_out[:, -1, :]
        last_struct = struct_embs[-1]
        combined = torch.cat([last_struct, temporal_emb], dim=1)
        attn_weights = torch.sigmoid(torch.matmul(combined, self.attn_w))
        fused = attn_weights * last_struct + (1 - attn_weights) * temporal_emb

        m = fused.size(0) - 1
        u = edges[:, 0].clamp(0, m)
        v = edges[:, 1].clamp(0, m)
        
        feat_u = fused[u]
        feat_v = fused[v]
        
        # 输出形状 (E, )
        probs = self.mlp(torch.cat([feat_u, feat_v], dim=1)).squeeze(-1)
        return probs, fused, last_struct, temporal_emb, attn_weights


# ========================= 4. 训练与评估 =========================
def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss, n = 0.0, 0
    for batch in dataloader:
        history, edges, labels = batch[0]
        history = [h.to(device) for h in history]
        edges = edges.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        probs, _, _, _, _ = model(history, edges)
        loss = F.binary_cross_entropy(probs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        n += 1
    return total_loss / max(1, n)


def evaluate(model, dataloader, device, debug=False):
    try:
        model.eval()
        preds, truths = [], []

        with torch.no_grad():
            for batch in dataloader:
                try:
                    history, edges, labels = batch[0]
                    history = [h.to(device) for h in history]
                    edges = edges.to(device)
                    
                    probs, _, _, _, _ = model(history, edges)
                    
                    preds.extend(probs.cpu().numpy().ravel().tolist())
                    truths.extend(labels.cpu().numpy().ravel().tolist())
                except Exception as e:
                    if debug:
                        print(f"[evaluate] batch 异常: {e}")
                    continue

        if len(preds) == 0:
            print("评估集合为空, 返回 (0.5, nan)")
            return 0.5, float('nan')

        preds_arr = np.array(preds, dtype=np.float64).ravel()
        truths_arr = np.array(truths, dtype=np.float64).ravel()
        
        mask = np.isfinite(preds_arr) & np.isfinite(truths_arr)
        preds_arr = preds_arr[mask]
        truths_arr = (truths_arr[mask] > 0.5).astype(np.float64)

        n_pos = int((truths_arr == 1).sum())
        n_neg = int((truths_arr == 0).sum())
        if debug:
            print(f"[evaluate] 过滤后={len(truths_arr)}, pos={n_pos}, neg={n_neg}")

        if n_pos == 0 or n_neg == 0:
            print(f"单一类别 (pos={n_pos}, neg={n_neg}), 返回 (0.5, nan)")
            return 0.5, float('nan')

        auc = _manual_auc(truths_arr, preds_arr)
        auprc = _manual_auprc(truths_arr, preds_arr)
        return auc, auprc

    except Exception as e:
        print(f"[evaluate] 外层异常: {e}")
        import traceback
        traceback.print_exc()
        return 0.5, float('nan')


# ========================= 5. 解释模块  =========================
def explain_edge(model, history_snapshots, edge, device):
    model.eval()
    edge = edge.to(device).unsqueeze(0)  
    model.zero_grad()
    
    prob, _, _, _, _ = model(history_snapshots, edge)
    prob.reshape(-1)[0].backward()

    grad_norm = None
    if hasattr(model.gcn.conv2, 'lin') and hasattr(model.gcn.conv2.lin, 'weight'):
        if model.gcn.conv2.lin.weight.grad is not None:
            grad_norm = model.gcn.conv2.lin.weight.grad.norm().item()
    elif hasattr(model.gcn.conv2, 'weight'):
        if model.gcn.conv2.weight.grad is not None:
            grad_norm = model.gcn.conv2.weight.grad.norm().item()

    if grad_norm is not None and np.isfinite(grad_norm):
        time_importance = np.array([grad_norm] * len(history_snapshots))
        time_importance = time_importance / (time_importance.sum() + 1e-8)
    else:
        time_importance = np.ones(len(history_snapshots)) / len(history_snapshots)
    print(f"时间快照重要性: {time_importance}")
    try:
        from torch_geometric.explain import GNNExplainer  # noqa
        print(f"结构解释: 可使用 GNNExplainer 对边 ({edge[0,0].item()}, {edge[0,1].item()}) 分析")
    except ImportError:
        print("GNNExplainer 未安装")
    return time_importance


# ========================= 6. 读取边文件 =========================
def detect_file_encoding(file_path):
    with open(file_path, 'rb') as f:
        raw = f.read(2 * 1024 * 1024)
    if raw.startswith(b'\xef\xbb\xbf'):
        return 'utf-8-sig'
    if raw.startswith(b'\xff\xfe') or raw.startswith(b'\xfe\xff'):
        return 'utf-16'
    for enc in ['utf-8', 'gbk', 'gb18030', 'latin-1']:
        try:
            raw.decode(enc)
            return enc
        except (UnicodeDecodeError, LookupError):
            continue
    return 'latin-1'


def load_edges_file(file_path, sep=',', encoding=None):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    if encoding is None:
        encoding = detect_file_encoding(file_path)
    print(f"[load_edges_file] 编码: {encoding}, 分隔符: {sep!r}")

    df = pd.read_csv(
        file_path, sep=sep, header=None,
        names=['src', 'dst', 'timestamp'], encoding=encoding,
        comment='#', skip_blank_lines=True, engine='python',
    )

    def _is_header(s):
        try:
            float(str(s).strip())
            return False
        except Exception:
            return True

    if len(df) > 0 and _is_header(df['timestamp'].iloc[0]):
        print("[load_edges_file] 首行为表头, 跳过重读")
        df = pd.read_csv(
            file_path, sep=sep, header=0,
            names=['src', 'dst', 'timestamp'], encoding=encoding,
            comment='#', skip_blank_lines=True, engine='python',
        )

    df['src'] = df['src'].astype(str).str.strip()
    df['dst'] = df['dst'].astype(str).str.strip()
    df = df[(df['src'] != '') & (df['dst'] != '')]

    if pd.api.types.is_numeric_dtype(df['timestamp']):
        v = df['timestamp'].iloc[0]
        unit = 'ms' if v > 1e12 else 's'
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit=unit)
    else:
        try:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        except Exception:
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce', format='mixed')
            except Exception:
                df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df = df.dropna(subset=['timestamp'])

    df = df.dropna(subset=['timestamp'])
    df = df[df['src'] != df['dst']].reset_index(drop=True)
    print(f"[load_edges_file] 加载 {len(df)} 条边, "
          f"时间范围 {df['timestamp'].min()} → {df['timestamp'].max()}")
    return df


# ========================= 7. 主程序 =========================
if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    data_file = r"./data/email-dnc.edges"

    print("\n>>> 步骤 1: 加载边文件")
    edge_df = load_edges_file(data_file, sep=',')
    if len(edge_df) == 0:
        raise RuntimeError("加载后无有效数据")

    print("\n>>> 步骤 2: 按月构建快照")
    snapshots = build_monthly_snapshots(edge_df)
    print(f"\n按月划分后: {len(snapshots)} 个快照")

    if len(snapshots) < 2:
        print("按月划分快照 < 2, 退化到按边数均分 4 段")
        snapshots = build_snapshots_by_split(edge_df, num_snapshots=4)
        if len(snapshots) < 2:
            raise RuntimeError("无法生成至少 2 个快照")

    T = len(snapshots)
    print(f"\n最终快照数量: {T}")
    for i, s in enumerate(snapshots):
        print(f"  快照[{i}] = {getattr(s, 'time_period', '?')}, 边数={s.edge_index.size(1)}")

    if T >= 5:
        window = min(3, T - 2)
    elif T == 4:
        window = 2
    else:
        window = 1
    if window >= T - 1:
        window = max(1, T - 2)
    print(f"\n滑动窗口: {window}")

    print("\n>>> 步骤 3: 构建训练/测试集")
    train_dataset, test_dataset = build_train_test_dataset(snapshots, window)
    print(f"训练时间步样本: {len(train_dataset)}, 测试时间步样本: {len(test_dataset)}")
    if len(train_dataset) == 0:
        raise RuntimeError("训练样本为空")

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=lambda x: x)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=lambda x: x)

    print("\n>>> 步骤 4: 初始化模型")
    model = DynamicModel(
        node_feat_dim=snapshots[0].x.shape[1],
        gcn_hidden=64, gcn_out=32, lstm_hidden=32, mlp_hidden=64
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("\n>>> 步骤 5: 训练 ")
    epochs = 50
    for epoch in range(epochs):
        loss = train_one_epoch(model, train_loader, optimizer, device)
        if (epoch + 1) % 10 == 0:
            train_auc, train_auprc = evaluate(
                model, train_loader, device, debug=(epoch == 9)
            )
            print(f"Epoch {epoch+1:3d}, Loss: {loss:.4f}, "
                  f"Train AUC: {train_auc:.4f}, Train AUPRC: {train_auprc:.4f}")

    print("\n>>> 步骤 6: 评估测试集")
    final_auc, final_auprc = evaluate(model, test_loader, device, debug=True)
    print(f"\n最终测试 AUC: {final_auc:.4f}, 最终测试 AUPRC: {final_auprc:.4f}")

    if len(test_dataset) > 0:
        sample_history, sample_edges, _ = test_dataset[0]
        sample_history = [h.to(device) for h in sample_history]
        sample_edge = sample_edges[0].to(device)  # 取第 1 条边用于解释
        print("\n--- 解释示例（测试集） ---")
        explain_edge(model, sample_history, sample_edge, device)
        print("解释完成")
    else:
        print("测试集为空")