# environment.py (新增获取历史实体的方法)
import networkx as nx
from collections import defaultdict
import numpy as np
import torch

class Env(object):
    def __init__(self, examples, config, state_action_space=None):
        self.config = config
        self.num_rel = config['num_rel']
        self.graph, self.label2nodes = self.build_graph(examples)
        self.NO_OP = self.num_rel
        self.ePAD = config['num_ent']
        self.rPAD = config['num_rel'] * 2 + 1
        self.tPAD = 0
        self.state_action_space = state_action_space
        if state_action_space:
            self.state_action_space_key = self.state_action_space.keys()
        # 额外存储所有四元组以便快速查询历史实体
        self.all_quadruples = examples

    def build_graph(self, examples):
        graph = nx.MultiDiGraph()
        label2nodes = defaultdict(set)
        examples.sort(key=lambda x: x[3], reverse=True)
        for example in examples:
            src = example[0]
            rel = example[1]
            dst = example[2]
            time = example[3]

            src_node = (src, time)
            dst_node = (dst, time)
            if src_node not in label2nodes[src]:
                graph.add_node(src_node, label=src)
            if dst_node not in label2nodes[dst]:
                graph.add_node(dst_node, label=dst)

            graph.add_edge(src_node, dst_node, relation=rel)
            graph.add_edge(dst_node, src_node, relation=rel+self.num_rel+1)

            label2nodes[src].add(src_node)
            label2nodes[dst].add(dst_node)
        return graph, label2nodes

    def get_history_entities(self, patient_entity, query_time):
        """
        获取患者在查询时间之前的所有历史就诊实体集合
        参数:
            patient_entity: 患者实体ID（通常作为主语出现）
            query_time: 查询时间戳
        返回:
            set: 历史实体集合
        """
        history_entities = set()
        # 遍历所有四元组，找出主语为患者且时间小于query_time的尾实体
        for quad in self.all_quadruples:
            if quad[0] == patient_entity and quad[3] < query_time:
                history_entities.add(quad[2])  # 添加尾实体（疾病或药物）
        return history_entities

    def get_state_actions_space_complete(self, entity, time, current_=False, max_action_num=None):
        if self.state_action_space:
            if (entity, time, current_) in self.state_action_space_key:
                return self.state_action_space[(entity, time, current_)]
        nodes = self.label2nodes[entity].copy()
        if current_:
            nodes = list(filter((lambda x: x[1] <= time), nodes))
        else:
            nodes = list(filter((lambda x: x[1] < time), nodes))
        nodes.sort(key=lambda x: x[1], reverse=True)
        actions_space = []
        i = 0
        for node in nodes:
            for src, dst, rel in self.graph.out_edges(node, data=True):
                actions_space.append((rel['relation'], dst[0], dst[1]))
                i += 1
                if max_action_num and i >= max_action_num:
                    break
            if max_action_num and i >= max_action_num:
                break
        return np.array(list(actions_space), dtype=np.dtype('int32'))

    def next_actions(self, entites, times, query_times, max_action_num=200, first_step=False):
        if self.config['cuda']:
            entites = entites.cpu()
            times = times.cpu()
            query_times = query_times.cpu()

        entites = entites.numpy()
        times = times.numpy()
        query_times = query_times.numpy()

        actions = self.get_padd_actions(entites, times, query_times, max_action_num, first_step)

        if self.config['cuda']:
            actions = torch.tensor(actions, dtype=torch.long, device='cuda')
        else:
            actions = torch.tensor(actions, dtype=torch.long)
        return actions

    def get_padd_actions(self, entites, times, query_times, max_action_num=200, first_step=False):
        actions = np.ones((entites.shape[0], max_action_num, 3), dtype=np.dtype('int32'))
        actions[:, :, 0] *= self.rPAD
        actions[:, :, 1] *= self.ePAD
        actions[:, :, 2] *= self.tPAD
        for i in range(entites.shape[0]):
            actions[i, 0, 0] = self.NO_OP
            actions[i, 0, 1] = entites[i]
            actions[i, 0, 2] = times[i]

            if times[i] == query_times[i]:
                action_array = self.get_state_actions_space_complete(entites[i], times[i], False)
            else:
                action_array = self.get_state_actions_space_complete(entites[i], times[i], True)

            if action_array.shape[0] == 0:
                continue

            start_idx = 1
            if first_step:
                start_idx = 0

            if action_array.shape[0] > (max_action_num - start_idx):
                actions[i, start_idx:, ] = action_array[:max_action_num-start_idx]
            else:
                actions[i, start_idx:action_array.shape[0]+start_idx, ] = action_array
        return actions
