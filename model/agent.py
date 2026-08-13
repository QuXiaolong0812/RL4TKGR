# agent.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class HistoryEncoder(nn.Module):
    """LSTM历史相关诊疗编码模块"""
    def __init__(self, config):
        super(HistoryEncoder, self).__init__()
        self.config = config
        self.lstm_cell = torch.nn.LSTMCell(input_size=config['action_dim'],
                                           hidden_size=config['state_dim'])

    def set_hiddenx(self, batch_size):
        """初始化隐藏状态为0"""
        if self.config['cuda']:
            self.hx = torch.zeros(batch_size, self.config['state_dim'], device='cuda')
            self.cx = torch.zeros(batch_size, self.config['state_dim'], device='cuda')
        else:
            self.hx = torch.zeros(batch_size, self.config['state_dim'])
            self.cx = torch.zeros(batch_size, self.config['state_dim'])

    def forward(self, prev_action, mask):
        """mask: True表示NO_OP操作，不更新历史编码"""
        self.hx_, self.cx_ = self.lstm_cell(prev_action, (self.hx, self.cx))
        self.hx = torch.where(mask, self.hx, self.hx_)
        self.cx = torch.where(mask, self.cx, self.cx_)
        return self.hx

class HistoryIrrelevantEncoder(nn.Module):
    """MLP历史无关诊疗编码模块"""
    def __init__(self, config):
        super(HistoryIrrelevantEncoder, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(config['mlp_input_dim'], config['mlp_hidden_dim']),
            nn.ReLU(),
            nn.Linear(config['mlp_hidden_dim'], config['state_dim'])
        )

    def forward(self, state_query_action):
        """state_query_action: 拼接了状态、查询和动作嵌入的向量"""
        return self.mlp(state_query_action)

class DynamicWeightModule(nn.Module):
    """动态权重分配模块：计算事件平衡因子β"""
    def __init__(self, config):
        super(DynamicWeightModule, self).__init__()
        self.fc = nn.Linear(config['ent_dim'] + config['rel_dim'] + config['time_dim'], 1)

    def forward(self, query_entity, query_relation, query_timestamp):
        """
        query_entity: [batch_size, ent_dim]
        query_relation: [batch_size, rel_dim]
        query_timestamp: [batch_size, time_dim]
        返回: β [batch_size, 1] 范围(0,1)
        """
        v_q = torch.cat([query_entity, query_relation, query_timestamp], dim=-1)
        beta = torch.sigmoid(self.fc(v_q))
        return beta

class DynamicEmbedding(nn.Module):
    """动态时间编码模块：使用cos函数编码时间差"""
    def __init__(self, n_ent, dim_ent, dim_t):
        super(DynamicEmbedding, self).__init__()
        self.ent_embs = nn.Embedding(n_ent, dim_ent - dim_t)
        self.w = torch.nn.Parameter((torch.from_numpy(1 / 10 ** np.linspace(0, 9, dim_t))).float())
        self.b = torch.nn.Parameter(torch.zeros(dim_t).float())

    def forward(self, entities, dt):
        dt = dt.unsqueeze(-1)
        batch_size = dt.size(0)
        seq_len = dt.size(1)

        dt = dt.view(batch_size, seq_len, 1)
        t = torch.cos(self.w.view(1, 1, -1) * dt + self.b.view(1, 1, -1))
        t = t.squeeze(1)  # [batch_size, time_dim]

        e = self.ent_embs(entities)
        return torch.cat((e, t), -1)

class StaticEmbedding(nn.Module):
    """静态实体嵌入"""
    def __init__(self, n_ent, dim_ent):
        super(StaticEmbedding, self).__init__()
        self.ent_embs = nn.Embedding(n_ent, dim_ent)

    def forward(self, entities, timestamps=None):
        return self.ent_embs(entities)

class Agent(nn.Module):
    def __init__(self, config):
        super(Agent, self).__init__()
        self.num_rel = config['num_rel']
        self.config = config

        # 特殊动作和填充索引
        self.NO_OP = self.num_rel
        self.ePAD = config['num_ent']
        self.rPAD = config['num_rel'] * 2 + 1
        self.tPAD = 0

        # 实体嵌入（支持动态时间编码）
        if self.config['entities_embeds_method'] == 'dynamic':
            self.ent_embs = DynamicEmbedding(config['num_ent']+1, config['ent_dim'], config['time_dim'])
        else:
            self.ent_embs = StaticEmbedding(config['num_ent']+1, config['ent_dim'])

        self.rel_embs = nn.Embedding(self.rPAD + 1, config['rel_dim'])

        # 双路径编码模块
        self.history_encoder = HistoryEncoder(config)           # LSTM历史相关编码
        self.history_irrelevant_encoder = HistoryIrrelevantEncoder(config)  # MLP历史无关编码

        # 动作评分模块：为历史相关和历史无关路径分别计算评分
        # 历史相关路径评分网络
        self.his_score_net = nn.Sequential(
            nn.Linear(config['state_dim'] + config['ent_dim'] + config['rel_dim'], config['mlp_hidden_dim']),
            nn.ReLU(),
            nn.Linear(config['mlp_hidden_dim'], config['action_dim'])
        )
        # 历史无关路径评分网络
        self.nhis_score_net = nn.Sequential(
            nn.Linear(config['state_dim'] + config['ent_dim'] + config['rel_dim'], config['mlp_hidden_dim']),
            nn.ReLU(),
            nn.Linear(config['mlp_hidden_dim'], config['action_dim'])
        )

        # 动态权重分配模块
        self.dynamic_weight = DynamicWeightModule(config)

    def forward(self, prev_relation, current_entities, current_timestamps,
                query_relation, query_entity, query_timestamps, action_space):
        """
        参数:
            prev_relation: [batch_size]
            current_entities: [batch_size]
            current_timestamps: [batch_size]
            query_relation: [batch_size, rel_dim]
            query_entity: [batch_size, ent_dim]
            query_timestamps: [batch_size]
            action_space: [batch_size, max_actions_num, 3] (relation, entity, timestamp)
        返回:
            loss: [batch_size]
            logits: [batch_size, max_actions_num]
            action_id: [batch_size, 1]
        """
        # 1. 诊疗嵌入模块：编码当前实体和时间差
        current_delta_time = query_timestamps - current_timestamps
        current_embds = self.ent_embs(current_entities, current_delta_time)  # [batch_size, ent_dim]
        prev_relation_embds = self.rel_embs(prev_relation)  # [batch_size, rel_dim]

        # 2. 构建掩码（用于填充和NO_OP操作）
        pad_mask = torch.ones_like(action_space[:, :, 0]) * self.rPAD
        pad_mask = torch.eq(action_space[:, :, 0], pad_mask)  # [batch_size, action_number]
        NO_OP_mask = torch.eq(prev_relation, torch.ones_like(prev_relation) * self.NO_OP)
        NO_OP_mask = NO_OP_mask.repeat(self.config['state_dim'], 1).transpose(1, 0)  # [batch_size, state_dim]

        # 3. 双路径编码
        # 历史相关路径编码（LSTM）
        prev_action_embedding = torch.cat([prev_relation_embds, current_embds], dim=-1)
        h_his = self.history_encoder(prev_action_embedding, NO_OP_mask)  # [batch_size, state_dim]

        # 历史无关路径编码（MLP）: 输入为[状态；查询实体；查询关系；当前动作嵌入]
        # 状态由LSTM输出表示，但历史无关路径不应依赖历史，故使用独立的可学习状态？论文公式4-7使用[s;p;Ea_n]
        # 这里简化：使用当前实体嵌入、查询嵌入和动作嵌入的拼接作为MLP输入
        # 为了与论文一致，我们使用一个与历史无关的编码器
        # 注意：历史无关编码的输入需要包含当前状态信息，但不包含历史LSTM状态，因此我们使用当前实体嵌入和查询信息
        state_irrelevant = torch.cat([current_embds, query_entity, query_relation], dim=-1)  # [batch_size, ent_dim+ent_dim+rel_dim]
        h_nhis = self.history_irrelevant_encoder(state_irrelevant)  # [batch_size, state_dim]

        # 4. 动作评分模块：为每个候选动作生成评分
        action_num = action_space.size(1)
        # 编码邻居实体和时间差
        neighbors_delta_time = query_timestamps.unsqueeze(-1).repeat(1, action_num) - action_space[:, :, 2]
        neighbors_entities = self.ent_embs(action_space[:, :, 1], neighbors_delta_time)  # [batch_size, action_num, ent_dim]
        neighbors_relations = self.rel_embs(action_space[:, :, 0])  # [batch_size, action_num, rel_dim]

        # 扩展状态和查询以匹配动作数量
        # 历史相关路径评分
        his_state = h_his.unsqueeze(1).repeat(1, action_num, 1)  # [batch_size, action_num, state_dim]
        his_query_entity = query_entity.unsqueeze(1).repeat(1, action_num, 1)
        his_query_relation = query_relation.unsqueeze(1).repeat(1, action_num, 1)
        his_input = torch.cat([his_state, his_query_entity, his_query_relation], dim=-1)  # [batch_size, action_num, state_dim+ent_dim+rel_dim]
        his_score_out = self.his_score_net(his_input)  # [batch_size, action_num, action_dim]
        his_relation_score = torch.sum(neighbors_relations * his_score_out[:, :, :self.config['rel_dim']], dim=2)
        his_entity_score = torch.sum(neighbors_entities * his_score_out[:, :, self.config['rel_dim']:], dim=2)
        his_scores = his_relation_score + his_entity_score  # [batch_size, action_num]

        # 历史无关路径评分
        nhis_state = h_nhis.unsqueeze(1).repeat(1, action_num, 1)
        nhis_input = torch.cat([nhis_state, his_query_entity, his_query_relation], dim=-1)
        nhis_score_out = self.nhis_score_net(nhis_input)
        nhis_relation_score = torch.sum(neighbors_relations * nhis_score_out[:, :, :self.config['rel_dim']], dim=2)
        nhis_entity_score = torch.sum(neighbors_entities * nhis_score_out[:, :, self.config['rel_dim']:], dim=2)
        nhis_scores = nhis_relation_score + nhis_entity_score

        # 动态权重分配：计算β
        query_timestamp_emb = self.ent_embs.ent_embs.weight.new_zeros(self.config['time_dim'])  # 实际应用中需编码时间戳，这里简化
        # 将查询时间戳转为向量（使用与动态编码相同的方式）
        delta_zero = torch.zeros_like(query_timestamps)
        query_timestamp_emb = self.ent_embs.ent_embs.weight.new_zeros((query_timestamps.size(0), self.config['time_dim']))
        # 时间嵌入：使用余弦编码
        w = self.ent_embs.w
        b = self.ent_embs.b
        dt = query_timestamps.unsqueeze(-1)
        query_timestamp_emb = torch.cos(w.view(1, -1) * dt + b.view(1, -1))  # [batch_size, time_dim]
        beta = self.dynamic_weight(query_entity, query_relation, query_timestamp_emb)  # [batch_size, 1]

        # 融合双路径评分
        scores = beta * his_scores + (1 - beta) * nhis_scores
        scores = scores.masked_fill(pad_mask, -1e10)

        # 计算动作概率和采样
        action_prob = torch.softmax(scores, dim=1)
        action_id = torch.multinomial(action_prob, 1)

        logits = torch.nn.functional.log_softmax(scores, dim=1)
        one_hot = torch.zeros_like(logits).scatter(1, action_id, 1)
        loss = - torch.sum(torch.mul(logits, one_hot), dim=1)

        # 返回beta用于奖励计算
        return loss, logits, action_id, beta

    # 以下方法为归纳推理支持，与论文无关，保留原样
    def get_im_embedding(self, cooccurrence_entities):
        entities = self.ent_embs.ent_embs.weight.data[cooccurrence_entities]
        im = torch.mean(entities, dim=0)
        return im

    def update_entity_embedding(self, entity, ims, mu):
        self.source_entity = self.ent_embs.ent_embs.weight.data[entity]
        self.ent_embs.ent_embs.weight.data[entity] = mu * self.source_entity + (1 - mu) * torch.mean(ims, dim=0)

    def entities_embedding_shift(self, entity, im, mu):
        self.source_entity = self.ent_embs.ent_embs.weight.data[entity]
        self.ent_embs.ent_embs.weight.data[entity] = mu * self.source_entity + (1 - mu) * im

    def back_entities_embedding(self, entity):
        self.ent_embs.ent_embs.weight.data[entity] = self.source_entity
