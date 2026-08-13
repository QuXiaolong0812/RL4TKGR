# policyGradient.py
import torch
import numpy as np
import math
from model.baseline import ReactiveBaseline

class PG(object):
    def __init__(self, config):
        self.config = config
        self.positive_reward = 1.0
        self.negative_reward = 0.0
        self.baseline = ReactiveBaseline(config, config['lambda'])
        self.now_epoch = 0

    def get_reward(self, current_entities, answers, history_entities, beta):
        """
        双通道聚合奖励函数
        参数:
            current_entities: [batch_size] 智能体最终选择的实体
            answers: [batch_size] 真实实体
            history_entities: list of set, 每个样本对应的历史实体集合（前n次诊疗出现过的实体）
            beta: [batch_size, 1] 事件平衡因子
        返回:
            reward: [batch_size] 双通道聚合奖励
        """
        batch_size = current_entities.size(0)
        # 基础奖励：是否正确
        base_reward = torch.where(current_entities == answers,
                                  torch.ones_like(current_entities, dtype=torch.float32) * self.positive_reward,
                                  torch.ones_like(current_entities, dtype=torch.float32) * self.negative_reward)

        # 历史相关奖励 R_his
        R_his = torch.zeros_like(base_reward, dtype=torch.float32)
        for i in range(batch_size):
            if current_entities[i] == answers[i] and current_entities[i].item() in history_entities[i]:
                # 计算历史出现频率 p_his
                # 注意：实际p_his需要根据实体在历史中出现的次数计算，这里简化：出现过则频率为1
                p_his = 1.0  # 实际应用中应从历史统计获得
                R_his[i] = 1.0 + p_his
            else:
                R_his[i] = 0.0

        # 历史无关奖励 R_nhis
        R_nhis = torch.where(current_entities == answers,
                             torch.ones_like(base_reward) * self.positive_reward,
                             torch.zeros_like(base_reward))

        # 双通道聚合奖励
        beta = beta.squeeze(-1)  # [batch_size]
        reward = beta * R_his + (1 - beta) * R_nhis
        return reward

    def calc_cum_discounted_reward(self, rewards):
        running_add = torch.zeros([rewards.shape[0]])
        cum_disc_reward = torch.zeros([rewards.shape[0], self.config['path_length']])
        if self.config['cuda']:
            running_add = running_add.cuda()
            cum_disc_reward = cum_disc_reward.cuda()

        cum_disc_reward[:, self.config['path_length'] - 1] = rewards
        for t in reversed(range(self.config['path_length'])):
            running_add = self.config['gamma'] * running_add + cum_disc_reward[:, t]
            cum_disc_reward[:, t] = running_add
        return cum_disc_reward

    def entropy_reg_loss(self, all_logits):
        all_logits = torch.stack(all_logits, dim=2)
        entropy_loss = - torch.mean(torch.sum(torch.mul(torch.exp(all_logits), all_logits), dim=1))
        return entropy_loss

    def calc_reinforce_loss(self, all_loss, all_logits, cum_discounted_reward):
        loss = torch.stack(all_loss, dim=1)
        base_value = self.baseline.get_baseline_value()
        final_reward = cum_discounted_reward - base_value

        reward_mean = torch.mean(final_reward)
        reward_std = torch.std(final_reward) + 1e-6
        final_reward = torch.div(final_reward - reward_mean, reward_std)

        loss = torch.mul(loss, final_reward)
        entropy_loss = self.config['ita'] * math.pow(self.config['zita'], self.now_epoch) * self.entropy_reg_loss(all_logits)

        total_loss = torch.mean(loss) - entropy_loss
        return total_loss