# episode.py
import torch
import torch.nn as nn

class Episode(nn.Module):
    def __init__(self, env, agent, config):
        super(Episode, self).__init__()
        self.config = config
        self.env = env
        self.agent = agent
        self.path_length = config['path_length']
        self.num_rel = config['num_rel']
        self.max_action_num = config['max_action_num']

    def forward(self, query_entities, query_timestamps, query_relations, history_entities_list=None):
        """
        参数:
            query_entities: [batch_size]
            query_timestamps: [batch_size]
            query_relations: [batch_size]
            history_entities_list: list of set, 每个样本的历史实体集合（用于奖励计算）
        返回:
            all_loss: list
            all_logits: list
            all_actions_idx: list
            current_entities: [batch_size]
            current_timestamps: [batch_size]
            betas: list of [batch_size,1]
        """
        query_entities_embeds = self.agent.ent_embs(query_entities, torch.zeros_like(query_timestamps))
        query_relations_embeds = self.agent.rel_embs(query_relations)

        current_entites = query_entities
        current_timestamps = query_timestamps
        prev_relations = torch.ones_like(query_relations) * self.num_rel  # NO_OP

        all_loss = []
        all_logits = []
        all_actions_idx = []
        all_betas = []

        self.agent.history_encoder.set_hiddenx(query_relations.shape[0])
        for t in range(self.path_length):
            first_step = (t == 0)

            action_space = self.env.next_actions(
                current_entites,
                current_timestamps,
                query_timestamps,
                self.max_action_num,
                first_step
            )

            loss, logits, action_id, beta = self.agent(
                prev_relations,
                current_entites,
                current_timestamps,
                query_relations_embeds,
                query_entities_embeds,
                query_timestamps,
                action_space,
            )

            chosen_relation = torch.gather(action_space[:, :, 0], dim=1, index=action_id).reshape(action_space.shape[0])
            chosen_entity = torch.gather(action_space[:, :, 1], dim=1, index=action_id).reshape(action_space.shape[0])
            chosen_entity_timestamps = torch.gather(action_space[:, :, 2], dim=1, index=action_id).reshape(action_space.shape[0])

            all_loss.append(loss)
            all_logits.append(logits)
            all_actions_idx.append(action_id)
            all_betas.append(beta)

            current_entites = chosen_entity
            current_timestamps = chosen_entity_timestamps
            prev_relations = chosen_relation

        # 返回所有步骤的beta，奖励计算时通常使用最后一步的beta
        return all_loss, all_logits, all_actions_idx, current_entites, current_timestamps, all_betas

    def beam_search(self, query_entities, query_timestamps, query_relations):
        """
        集束搜索用于测试，无需返回beta
        """
        batch_size = query_entities.shape[0]
        query_entities_embeds = self.agent.ent_embs(query_entities, torch.zeros_like(query_timestamps))
        query_relations_embeds = self.agent.rel_embs(query_relations)

        self.agent.history_encoder.set_hiddenx(batch_size)

        current_entites = query_entities
        current_timestamps = query_timestamps
        prev_relations = torch.ones_like(query_relations) * self.num_rel
        action_space = self.env.next_actions(current_entites, current_timestamps,
                                             query_timestamps, self.max_action_num, True)
        loss, logits, action_id, beta = self.agent(
            prev_relations,
            current_entites,
            current_timestamps,
            query_relations_embeds,
            query_entities_embeds,
            query_timestamps,
            action_space
        )

        action_space_size = action_space.shape[1]
        beam_size = min(self.config['beam_size'], action_space_size)
        beam_log_prob, top_k_action_id = torch.topk(logits, beam_size, dim=1)
        beam_log_prob = beam_log_prob.reshape(-1)

        current_entites = torch.gather(action_space[:, :, 1], dim=1, index=top_k_action_id).reshape(-1)
        current_timestamps = torch.gather(action_space[:, :, 2], dim=1, index=top_k_action_id).reshape(-1)
        prev_relations = torch.gather(action_space[:, :, 0], dim=1, index=top_k_action_id).reshape(-1)
        self.agent.history_encoder.hx = self.agent.history_encoder.hx.repeat(1, 1, beam_size).reshape([batch_size * beam_size, -1])
        self.agent.history_encoder.cx = self.agent.history_encoder.cx.repeat(1, 1, beam_size).reshape([batch_size * beam_size, -1])

        for t in range(1, self.path_length):
            query_timestamps_roll = query_timestamps.repeat(beam_size, 1).permute(1, 0).reshape(-1)
            query_entities_embeds_roll = query_entities_embeds.repeat(1, 1, beam_size).reshape([batch_size * beam_size, -1])
            query_relations_embeds_roll = query_relations_embeds.repeat(1, 1, beam_size).reshape([batch_size * beam_size, -1])

            action_space = self.env.next_actions(current_entites, current_timestamps,
                                                 query_timestamps_roll, self.max_action_num)
            loss, logits, action_id, beta = self.agent(
                prev_relations,
                current_entites,
                current_timestamps,
                query_relations_embeds_roll,
                query_entities_embeds_roll,
                query_timestamps_roll,
                action_space
            )

            hx_tmp = self.agent.history_encoder.hx.reshape(batch_size, beam_size, -1)
            cx_tmp = self.agent.history_encoder.cx.reshape(batch_size, beam_size, -1)

            beam_tmp = beam_log_prob.repeat([action_space_size, 1]).transpose(1, 0)
            beam_tmp += logits
            beam_tmp = beam_tmp.reshape(batch_size, -1)

            beam_size = min(self.config['beam_size'], beam_tmp.shape[1])
            top_k_log_prob, top_k_action_id = torch.topk(beam_tmp, beam_size, dim=1)

            offset = top_k_action_id // action_space_size
            offset = offset.unsqueeze(-1).repeat(1, 1, self.config['state_dim'])
            self.agent.history_encoder.hx = torch.gather(hx_tmp, dim=1, index=offset).reshape([batch_size * beam_size, -1])
            self.agent.history_encoder.cx = torch.gather(cx_tmp, dim=1, index=offset).reshape([batch_size * beam_size, -1])

            current_entites = torch.gather(action_space[:, :, 1].reshape(batch_size, -1), dim=1, index=top_k_action_id).reshape(-1)
            current_timestamps = torch.gather(action_space[:, :, 2].reshape(batch_size, -1), dim=1, index=top_k_action_id).reshape(-1)
            prev_relations = torch.gather(action_space[:, :, 0].reshape(batch_size, -1), dim=1, index=top_k_action_id).reshape(-1)
            beam_log_prob = top_k_log_prob.reshape(-1)

        return action_space[:, :, 1].reshape(batch_size, -1), beam_log_prob.reshape(batch_size, -1)