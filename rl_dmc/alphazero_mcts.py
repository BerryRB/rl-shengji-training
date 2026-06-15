# -*- coding: utf-8 -*-
"""
AlphaZero MCTS引擎 for 升级(Trump)游戏 - V28 单模型版

设计要点：
1. 单模型服务庄闲所有位置，obs_v13已编码is_banker特征
2. 自对弈时4人共用同一模型+MCTS
3. Value网络无Tanh截断
4. 修复所有V28已知bug：树展开、回传符号、温度退火
5. BUG修复：simulate while条件、expand温度、pi温度幂次
6. 信息隔离修复：MCTS搜索前对对手手牌做determinization（随机重分配），
   避免利用完美信息做搜索（升级是不完美信息游戏）
7. V28-3: 消除deepcopy——MCTSNode不再存储game_state，
   改用save_state/restore_state + lazy reconstruction
"""

import numpy as np
import logging
import random

logger = logging.getLogger(__name__)


def determinize_game(game, current_pid):
    """
    对游戏状态做determinization：将非当前玩家的手牌随机重分配。
    
    升级是不完美信息游戏，当前玩家不应知道对手（及队友）的手牌。
    MCTS搜索如果直接用完整game_state（含所有手牌），等同于"偷看"对手的牌。
    修复方案：将非当前玩家的手牌随机洗牌后重新分配，保持每人手牌数不变。
    
    注意：此函数直接修改game对象。调用方需自行save_state/restore_state保护原始状态。
    
    Args:
        game: 游戏状态（会被直接修改）
        current_pid: 当前搜索的玩家ID（此玩家手牌保持不变）
    """
    other_pids = [p for p in range(4) if p != current_pid]
    
    # 收集其他3个玩家的所有手牌
    other_cards = []
    card_counts = {}
    for p in other_pids:
        pl = game.room.players[p]
        count = 0
        for suit in list(pl.cards_in_hand.keys()):
            other_cards.extend([(suit, c) for c in pl.cards_in_hand[suit]])
            count += len(pl.cards_in_hand[suit])
            pl.cards_in_hand[suit] = []  # 清空
        card_counts[p] = count
    
    # 随机洗牌后重新分配
    random.shuffle(other_cards)
    idx = 0
    for p in other_pids:
        n = card_counts[p]
        assigned = other_cards[idx:idx + n]
        idx += n
        pl = game.room.players[p]
        for suit, c in assigned:
            if suit in pl.cards_in_hand:
                pl.cards_in_hand[suit].append(c)
            else:
                pl.cards_in_hand[suit] = [c]


class MCTSNode:
    """MCTS树节点（V28-3: 不存储game_state，用current_player和terminal_payoffs替代）"""
    __slots__ = ['parent', 'action_108', 'children',
                 'N', 'W', 'Q', 'P', 'legal_actions_108', 'legal_mask',
                 'is_expanded', 'current_player', 'terminal_payoffs']

    def __init__(self, parent=None, action_108=None, current_player=-1):
        self.parent = parent
        self.action_108 = action_108
        self.children = {}
        self.N = 0
        self.W = 0.0
        self.Q = 0.0
        self.P = {}
        self.legal_actions_108 = []
        self.legal_mask = None
        self.is_expanded = False
        self.current_player = current_player
        self.terminal_payoffs = None  # 终端节点的payoff缓存


class AlphaZeroMCTS:
    """
    AlphaZero PUCT MCTS - 单模型版（含determinization信息隔离）
    
    V28-3: 消除deepcopy。核心改动：
    - MCTSNode不存储game_state
    - simulate()通过save_state/restore_state + replay路径来获取叶节点状态
    - expand()接收game参数（调用方提供当前状态的game）
    - backprop使用node.current_player替代node.game_state.get_current_player()
    """

    def __init__(self, policy_fn, value_fn, c_puct=1.5, n_simulations=25,
                 temperature=1.0, bankers=None, use_determinization=True,
                 tree_reuse=False):
        """
        Args:
            policy_fn: fn(obs_224) -> logits_108
            value_fn: fn(obs_224) -> float (无Tanh，可输出任意范围)
            c_puct: PUCT探索常数
            n_simulations: 每次模拟次数
            temperature: 根节点动作选择温度（仅影响pi计算，不影响P值）
            bankers: 庄家player_id列表，用于value回传时的同队判断
            use_determinization: 是否在搜索前做手牌随机重分配（防信息泄露）
            tree_reuse: 是否重用上一步的MCTS子树（衰减N*0.5）
        """
        self.policy_fn = policy_fn
        self.value_fn = value_fn
        self.c_puct = c_puct
        self.n_simulations = n_simulations
        self.temperature = temperature
        self.bankers = bankers or [0, 2]
        self.use_determinization = use_determinization
        self.tree_reuse = tree_reuse

    def _get_obs(self, game, pid, bankers):
        """获取观察向量"""
        from rl_dmc.obs_v13 import encode_obs_v13
        return encode_obs_v13(game, pid, bankers).astype(np.float32)

    def _get_legal_mask(self, game, pid):
        """获取合法动作mask"""
        from rl_dmc.obs_v13 import get_legal_action_mask_108
        return get_legal_action_mask_108(game, pid).astype(np.float32)

    def _is_banker(self, pid):
        return pid in self.bankers

    def _same_team(self, pid1, pid2):
        """判断两个玩家是否同队（庄家0,2 vs 闲家1,3）"""
        return (pid1 % 2) == (pid2 % 2)

    def _reconstruct_state(self, root_game, path):
        """从root_game出发，沿path回放动作，将game推进到叶节点状态。
        
        调用前：root_game处于根节点状态（已save_state）
        调用后：root_game处于叶节点状态（需要restore_state恢复）
        
        Args:
            root_game: 根节点的game对象
            path: [(node, action_108), ...] 从根到叶的路径
        
        Returns:
            None（直接修改root_game的状态）
        """
        from rl_dmc.obs_v13 import action108_to_action_idx
        
        for node, action_108 in path:
            cpid = root_game.get_current_player()
            if cpid >= 0:
                legal = root_game.get_legal_actions(cpid)
                legal_idx = action108_to_action_idx(action_108, legal)
                if legal_idx < 0:
                    # 合法动作不匹配，跳过（极端情况）
                    break
                root_game.step(legal_idx)
            else:
                break

    def expand(self, node, game):
        """
        展开节点：用网络评估当前状态
        
        V28-3: 不再从node.game_state获取状态，改为接收game参数。
        node.current_player从game获取。
        
        注意：P值始终用原始logits计算（不应用温度）。
        温度只影响search()中pi的计算（pi ∝ N^(1/τ)）。
        """
        pid = game.get_current_player()
        node.current_player = pid
        
        # 游戏已结束→终端节点处理在simulate中完成
        # 正常不会到达这里（simulate先检查pid<0）
        if pid < 0:
            node.is_expanded = True
            node.legal_actions_108 = []
            payoffs = game.get_payoffs()
            node.terminal_payoffs = payoffs
            return float(payoffs[0])  # 安全fallback
        
        obs = self._get_obs(game, pid, self.bankers)
        mask = self._get_legal_mask(game, pid)
        
        # 检查是否有合法动作
        legal_indices = np.where(mask > 0)[0]
        if len(legal_indices) == 0:
            node.is_expanded = True
            node.legal_actions_108 = []
            payoffs = game.get_payoffs()
            node.terminal_payoffs = payoffs
            return float(payoffs[pid])

        # 网络前向
        logits = self.policy_fn(obs)
        value = self.value_fn(obs)

        node.legal_actions_108 = legal_indices.tolist()
        node.legal_mask = mask

        # Masked softmax计算先验概率（不用温度，P是网络原始输出）
        legal_logits = logits[legal_indices]
        max_l = np.max(legal_logits)
        exp_l = np.exp(legal_logits - max_l)
        probs = exp_l / (np.sum(exp_l) + 1e-8)

        # 存储先验概率
        for i, a108 in enumerate(legal_indices):
            node.P[a108] = float(probs[i])

        node.is_expanded = True
        return float(value)

    def select_child(self, node):
        """PUCT选择子节点
        
        注意Q值视角转换：child.Q是从child_pid视角的，
        但select需要从parent_pid视角评估，不同队时取负。
        """
        best_score = -float('inf')
        best_action = None
        # AlphaZero标准：total_N = parent的访问次数
        total_N = node.N + 1  # +1防止除零
        parent_pid = node.current_player

        for a108 in node.legal_actions_108:
            child = node.children.get(a108)
            if child is None:
                Q = 0.0
                N_a = 0
            else:
                # Q值视角转换：child.Q从child_pid视角→parent_pid视角
                child_pid = child.current_player
                if child_pid >= 0 and not self._same_team(parent_pid, child_pid):
                    Q = -child.Q  # 不同队：翻转
                else:
                    Q = child.Q   # 同队或child_pid<0：直接用
                N_a = child.N

            U = self.c_puct * node.P.get(a108, 0) * np.sqrt(total_N) / (1 + N_a)
            score = Q + U

            if score > best_score:
                best_score = score
                best_action = a108

        return best_action

    def simulate(self, root_game, root):
        """执行一次MCTS模拟（选择→展开→回传）
        
        V28-3: 使用save_state/restore_state + lazy reconstruction替代deepcopy。
        
        流程：
        1. 保存root_game状态
        2. 沿树下行选择叶节点，同时回放动作到root_game
        3. 展开叶节点（用root_game当前状态）
        4. 回传value
        5. 恢复root_game状态
        """
        from rl_dmc.obs_v13 import action108_to_action_idx
        
        # 1. 保存根状态
        saved_state = root_game.save_state()
        
        node = root
        path = []  # (node, action_108) 列表

        # 2. 选择：沿树下行直到叶节点，同时回放动作
        while node.is_expanded and node.legal_actions_108:
            action_108 = self.select_child(node)
            if action_108 is None:
                break
            path.append((node, action_108))

            if action_108 not in node.children:
                # 创建子节点（不存储game_state）
                # 先回放动作到root_game
                cpid = root_game.get_current_player()
                if cpid >= 0:
                    legal = root_game.get_legal_actions(cpid)
                    legal_idx = action108_to_action_idx(action_108, legal)
                    if legal_idx < 0:
                        # 合法动作不匹配（极端情况），跳过
                        path.pop()  # 移除这条路径
                        break
                    root_game.step(legal_idx)
                
                child_pid = root_game.get_current_player()
                child = MCTSNode(parent=node, action_108=action_108,
                                 current_player=child_pid)
                node.children[action_108] = child

            else:
                # 已有子节点：回放动作到root_game
                cpid = root_game.get_current_player()
                if cpid >= 0:
                    legal = root_game.get_legal_actions(cpid)
                    legal_idx = action108_to_action_idx(action_108, legal)
                    if legal_idx >= 0:
                        root_game.step(legal_idx)
                    else:
                        break
                else:
                    break

            node = node.children[action_108]

        # 3. 展开叶节点
        is_terminal = False
        terminal_payoffs = None

        if not node.is_expanded:
            pid = root_game.get_current_player()
            node.current_player = pid
            if pid < 0 or len(root_game.get_legal_actions(max(pid, 0))) == 0:
                # 终端节点：用真实payoff
                node.is_expanded = True
                node.legal_actions_108 = []
                is_terminal = True
                terminal_payoffs = root_game.get_payoffs()
                node.terminal_payoffs = terminal_payoffs
                # value取"导致此状态的动作的执行者"的视角
                if path:
                    last_parent_pid = path[-1][0].current_player
                    value = float(terminal_payoffs[last_parent_pid])
                else:
                    value = float(terminal_payoffs[pid if pid >= 0 else 0])
            else:
                value = self.expand(node, root_game)
        else:
            # 已展开但无合法动作（终端节点），用payoff
            if not node.legal_actions_108:
                is_terminal = True
                terminal_payoffs = node.terminal_payoffs
                if terminal_payoffs is None:
                    # 兜底：用当前game获取
                    terminal_payoffs = root_game.get_payoffs()
                    node.terminal_payoffs = terminal_payoffs
                if path:
                    last_parent_pid = path[-1][0].current_player
                    value = float(terminal_payoffs[last_parent_pid])
                else:
                    value = float(terminal_payoffs[0])
            else:
                value = 0.0

        # 4. 回传：沿路径向上更新
        # value是从"最后出牌者(parent_pid)"视角的
        for parent, action_108 in reversed(path):
            parent.N += 1
            parent_pid = parent.current_player
            child = parent.children.get(action_108)
            if child is not None:
                child_pid = child.current_player
            else:
                child_pid = -1

            # 终端节点或child_pid<0：用payoff直接获取parent视角的value
            if is_terminal and terminal_payoffs is not None:
                value = float(terminal_payoffs[parent_pid])
                is_terminal = False  # 只在最近一层用payoff，后续正常翻转
            else:
                # 正常翻转：如果parent和child不同队，value翻转
                if child_pid >= 0 and not self._same_team(parent_pid, child_pid):
                    value = -value
                elif child_pid < 0:
                    pass

            parent.W += value
            parent.Q = parent.W / parent.N

        # 5. 恢复根状态
        root_game.restore_state(saved_state)

    def search(self, game, current_pid, bankers=None):
        """
        执行MCTS搜索，返回改进的策略和最佳动作

        关键改进：搜索前对game_state做determinization（随机重分配对手手牌），
        防止MCTS利用对手的隐藏手牌信息做完美信息搜索。
        每次search只做一次determinization（25次模拟共享同一确定化状态），
        这是"single-determinization MCTS"的标准做法。
        
        V28-3: 不再deepcopy game，determinize_game内部用save/restore保护原状态。

        Args:
            game: 当前游戏状态（真实状态，搜索后恢复）
            current_pid: 当前玩家ID
            bankers: 庄家ID列表（更新，因为每局可能不同）

        Returns:
            dict: {'pi_108': ndarray, 'best_action_108': int, 'visit_counts': dict}
        """
        if bankers is not None:
            self.bankers = bankers

        # 信息隔离：determinization
        # 保存原始状态，determinize_game会修改game然后我们用修改后的版本搜索
        # 搜索结束后恢复
        original_state = game.save_state()
        
        if self.use_determinization:
            determinize_game(game, current_pid)
        # else: 不做determinization（仅用于对比测试）

        # 创建新根节点
        root_pid = game.get_current_player()
        root = MCTSNode(current_player=root_pid)
        # 展开根节点
        self.expand(root, game)

        # 执行模拟（每次simulate会save/restore root_game状态）
        for _ in range(self.n_simulations):
            self.simulate(game, root)

        # 恢复原始状态
        game.restore_state(original_state)

        # 计算改进策略
        # AlphaZero标准：pi ∝ N^(1/τ)
        pi_108 = np.zeros(108, dtype=np.float32)
        visit_counts = {}
        total_visits = 0

        for a108 in root.legal_actions_108:
            child = root.children.get(a108)
            n = child.N if child is not None else 0
            visit_counts[a108] = n
            # 温度幂次：τ控制策略尖锐程度
            pi_108[a108] = n ** (1.0 / max(self.temperature, 0.1))
            total_visits += n

        # 归一化
        pi_sum = pi_108.sum()
        if pi_sum > 0:
            pi_108 /= pi_sum
        else:
            # Fallback 1: 所有visit=0，用先验概率P
            for a108 in root.legal_actions_108:
                pi_108[a108] = root.P.get(a108, 0)
            pi_sum = pi_108.sum()
            if pi_sum > 0:
                pi_108 /= pi_sum
            else:
                # Fallback 2: uniform
                if root.legal_actions_108:
                    for a108 in root.legal_actions_108:
                        pi_108[a108] = 1.0 / len(root.legal_actions_108)

        # 选择最佳动作（按visit count）
        if total_visits > 0:
            best_action_108 = max(visit_counts, key=visit_counts.get)
        else:
            # fallback：选先验概率最大的合法动作
            if root.legal_actions_108:
                best_action_108 = max(root.legal_actions_108, key=lambda a: root.P.get(a, 0))
            else:
                best_action_108 = 0

        return {
            'pi_108': pi_108,
            'best_action_108': best_action_108,
            'visit_counts': visit_counts
        }


def alphazero_self_play_game(model, n_simulations=25, c_puct=1.5, device='cpu',
                              temperature=1.0, use_determinization=True):
    """
    单模型自对弈一局

    Args:
        model: AlphaZeroNet实例
        n_simulations: MCTS模拟次数
        c_puct: PUCT探索常数
        device: 计算设备
        temperature: 根节点温度（控制探索程度）
        use_determinization: 是否使用手牌随机重分配（防信息泄露）

    Returns:
        tuple: (data, payoffs)
            data: list of (obs, pi_108, mask, z) 元组
            payoffs: np.ndarray, 4人payoff向量
    """
    import torch
    from rl_shengji.env import ShengjiGame
    from rl_dmc.obs_v13 import encode_obs_v13, get_legal_action_mask_108, action108_to_action_idx

    game = ShengjiGame()
    bankers = list(game.room.bankers) if game.room.bankers else [0, 2]

    model.eval()
    game_data = []  # (obs, pi, mask, pid)

    # 创建MCTS引擎
    engine = AlphaZeroMCTS(
        policy_fn=model.policy_fn,
        value_fn=model.value_fn,
        c_puct=c_puct,
        n_simulations=n_simulations,
        temperature=temperature,
        bankers=bankers,
        use_determinization=use_determinization,
    )

    for _ in range(200):  # 安全上限
        pid = game.get_current_player()
        if pid < 0:
            break

        legal = game.get_legal_actions(pid)
        if not legal:
            break

        obs = encode_obs_v13(game, pid, bankers).astype(np.float32)
        mask = get_legal_action_mask_108(game, pid).astype(np.float32)

        # MCTS搜索（内部会做determinization，搜索后game状态已恢复）
        result = engine.search(game, pid, bankers)
        pi_108 = result['pi_108']
        best_a108 = result['best_action_108']

        # 转换为动作
        legal_idx = action108_to_action_idx(best_a108, legal)
        if legal_idx < 0:
            legal_idx = 0

        game_data.append((obs, pi_108, mask, pid))

        game.step(legal_idx)

    # 计算回报
    payoffs = game.get_payoffs()
    data = []
    for obs, pi, mask, pid in game_data:
        z = float(payoffs[pid])
        data.append((obs, pi, mask, z))

    return data, payoffs
