# trainer.py (需要新增或修改)
import torch
import os
import logging

class Trainer(object):
    def __init__(self, episode, pg, optimizer, args, distributions=None):
        self.episode = episode
        self.pg = pg
        self.optimizer = optimizer
        self.args = args
        self.distributions = distributions

    def train_epoch(self, dataloader, num_samples):
        self.episode.train()
        total_loss = 0.0
        total_reward = 0.0
        for src_batch, rel_batch, dst_batch, time_batch in dataloader:
            if self.args.cuda:
                src_batch = src_batch.cuda()
                rel_batch = rel_batch.cuda()
                dst_batch = dst_batch.cuda()
                time_batch = time_batch.cuda()

            # 获取每个样本的历史实体集合（需要从环境或预处理中获取）
            # 此处简化：调用环境的一个方法获取历史实体
            history_entities_list = []
            for i in range(src_batch.size(0)):
                # 获取该患者前time_batch[i]次就诊的所有实体
                hist_set = self.episode.env.get_history_entities(src_batch[i].item(), time_batch[i].item())
                history_entities_list.append(hist_set)

            all_loss, all_logits, all_actions_idx, final_entities, final_timestamps, all_betas = self.episode(
                src_batch, time_batch, rel_batch, history_entities_list
            )

            # 计算奖励（使用最后一步的beta）
            rewards = self.pg.get_reward(final_entities, dst_batch, history_entities_list, all_betas[-1])
            cum_disc_reward = self.pg.calc_cum_discounted_reward(rewards.unsqueeze(1).repeat(1, self.args.path_length))

            # 计算损失
            reinforce_loss = self.pg.calc_reinforce_loss(all_loss, all_logits, cum_disc_reward)

            self.optimizer.zero_grad()
            reinforce_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.episode.parameters(), self.args.clip_gradient)
            self.optimizer.step()

            # 更新基线
            self.pg.baseline.update(torch.mean(rewards))

            total_loss += reinforce_loss.item() * src_batch.size(0)
            total_reward += torch.sum(rewards).item()
            self.pg.now_epoch += 1

        return total_loss / num_samples, total_reward / num_samples

    def save_model(self, filename='checkpoint.pth'):
        path = os.path.join(self.args.save_path, filename)
        torch.save({
            'model_state_dict': self.episode.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        logging.info(f"Model saved to {path}")