"""obs_v12.py — 紧凑观测编码 (764→327维)

V11→V12 改动：
1. 手牌: 108→54维 (card_type count 0/0.5/1.0 替代 one-hot)
2. 当前轮: 432→165维 (3位×54+3位has_played，去掉位置3全零)
3. 已出牌: 108→54维 (card_type count 替代 one-hot)
4. 元信息: 45→12维 (紧凑编码)
5. Extra: 71→42维 (去掉绝门主牌10维+绝门合并confirmed/suspected)
6. 新增关键信息: +20维 (临时赢家/距80分/各玩家已出分牌/出牌首引花色等)

总计: 327维 (减少57%)
"""

import numpy as np
from typing import List, Set, Dict, Tuple

from server.card import Card
from server.constants import FIXED_ZHU_NAMES
from rl_shengji.env import (
    _CARD_TYPE_TO_IDS, NUM_CARDS, ShengjiGame, cards_to_ids
)

# ═══════════════════════════════════════════
# 54 card_type → index 映射
# ═══════════════════════════════════════════
_CARD_TYPES_SORTED = sorted(_CARD_TYPE_TO_IDS.keys())
_CT2IDX = {ct: i for i, ct in enumerate(_CARD_TYPES_SORTED)}
_IDX2CT = {i: ct for ct, i in _CT2IDX.items()}
NUM_CARD_TYPES = 54

# suit code → index
_SUIT2IDX = {'a': 0, 'b': 1, 'c': 2, 'd': 3, 'z': 4}
NUM_SUITS = 5

# rank → value map (for extracting rank info)
_RANK_VALUES = {}
for ct in _CARD_TYPES_SORTED:
    parts = ct.split('-')
    _RANK_VALUES[ct] = int(parts[1])  # value used for sorting

# 分牌card_type indices
_SCORE_CT_INDICES = []
for ct in _CARD_TYPES_SORTED:
    rank = ct.split('-')[0]
    if rank in ('5', '10', 'K'):
        _SCORE_CT_INDICES.append(_CT2IDX[ct])


def _card_type(ct: str) -> str:
    """Extract card type string from 'rank-value-suit' format"""
    return ct


def _card_suit(ct: str) -> int:
    """Get suit index from card type"""
    parts = ct.split('-')
    return _SUIT2IDX.get(parts[2] if len(parts) > 2 else 'z', 4)


def _card_is_trump(ct: str, trump_suit: str, now_level: str = None) -> bool:
    """Check if card type is trump
    
    主牌包括: 亮主花色牌 + 级牌(now_level对应rank的所有花色) + 大小王
    """
    parts = ct.split('-')
    suit = parts[2] if len(parts) > 2 else 'z'
    rank_str = parts[0]
    # 亮主花色牌
    if suit == trump_suit:
        return True
    # 小王大王
    if rank_str in ('w', 'W'):
        return True
    # 级牌（所有花色的当前级别rank都是主牌）
    if now_level is not None and rank_str == now_level:
        return True
    return False


def _count_card_types(cards) -> Dict[str, int]:
    """Count occurrences of each card_type in a list of Card objects or dict"""
    counts = {}
    if isinstance(cards, dict):
        # cards_in_hand format: {suit: [Card, ...]}
        for suit, card_list in cards.items():
            for c in card_list:
                ct = c.card_type
                counts[ct] = counts.get(ct, 0) + 1
    else:
        for c in cards:
            ct = c.card_type
            counts[ct] = counts.get(ct, 0) + 1
    return counts


def _encode_hand(hand_cards) -> np.ndarray:
    """Encode hand as 54-dim count vector (0/0.5/1.0)"""
    rep = np.zeros(NUM_CARD_TYPES, dtype=np.float32)
    counts = _count_card_types(hand_cards)
    for ct, cnt in counts.items():
        if ct in _CT2IDX:
            rep[_CT2IDX[ct]] = cnt / 2.0  # 0, 0.5, or 1.0
    return rep


def _encode_trick_position(cards, used_cts: Set[str]) -> Tuple[np.ndarray, bool]:
    """Encode one position in current trick as 54-dim + has_played flag
    
    Returns: (54-dim card_type one-hot, has_played)
    """
    rep = np.zeros(NUM_CARD_TYPES, dtype=np.float32)
    has_played = False
    if cards:
        has_played = True
        for c in cards:
            ct = c.card_type
            if ct in _CT2IDX:
                rep[_CT2IDX[ct]] = 1.0
    return rep, has_played


def _encode_played_cards(epoch_history, current_player: int, hand_cts: Dict[str, int]) -> np.ndarray:
    """Encode all played cards as 54-dim count vector
    
    Counts how many of each card_type have been played (0/0.5/1.0)
    epoch_history format: list of dicts with 'cards' (list of list) and 'players' (list of int)
    """
    rep = np.zeros(NUM_CARD_TYPES, dtype=np.float32)
    played_cts = {}
    
    for trick in epoch_history:
        cards_list = trick.get('cards', [])
        for card_group in cards_list:
            for c in card_group:
                ct = c.card_type
                played_cts[ct] = played_cts.get(ct, 0) + 1
    
    for ct, cnt in played_cts.items():
        if ct in _CT2IDX:
            rep[_CT2IDX[ct]] = cnt / 2.0
    
    return rep


def _infer_void_suits(epoch_history, player_id, trump_suit, now_level=None):
    """从历史出牌推断其他玩家是否缺某花色
    
    规则（基于升级游戏强制跟牌规则）：
    - 首出副牌时，你有该花色必须跟；不跟说明你缺该花色
    - 跟了主牌（亮主花色/级牌/王）→确认缺首引花色（你本来可以跟更小的副牌却出了主牌，说明没牌可跟）
    - 跟了其他副牌→确认缺首引花色（更直接）
    - 首出主牌时→不能判断绝门（主牌时跟牌可出任意副牌）
    - 首出者行为是自愿选择，不能从首出判断绝门
    
    Args:
        now_level: 当前级别字符串('2','3',...,'A')，用于判断级牌
    Returns: dict {player_id: {suit: 'confirmed'}}
    """
    void_info = {}
    
    for trick in epoch_history:
        players = trick.get('players', [])
        cards_list = trick.get('cards', [])
        if not players or not cards_list:
            continue
        
        # 首引花色
        lead_cards = cards_list[0]
        if not lead_cards:
            continue
        lead_ct = lead_cards[0].card_type
        lead_suit = lead_ct.split('-')[2] if len(lead_ct.split('-')) > 2 else 'z'
        
        # 首出主牌时，跟牌可出任意副牌，不能判断绝门
        lead_is_trump = _card_is_trump(lead_ct, trump_suit, now_level)
        if lead_is_trump:
            continue
        
        # 检查跟牌者
        for i in range(1, len(players)):
            pid = players[i]
            if pid == player_id:
                continue  # 不推断自己
            if i >= len(cards_list) or not cards_list[i]:
                continue
            
            follow_ct = cards_list[i][0].card_type
            follow_suit = follow_ct.split('-')[2] if len(follow_ct.split('-')) > 2 else 'z'
            follow_is_trump = _card_is_trump(follow_ct, trump_suit, now_level)
            
            if pid not in void_info:
                void_info[pid] = {}
            
            if follow_suit != lead_suit:
                # 没跟首引花色→确认缺该花色
                # 无论跟的是主牌还是其他副牌，都说明没有首引花色的牌可出
                void_info[pid][lead_suit] = 'confirmed'
    
    return void_info


def _get_void_info(game, player_id: int, bankers: List[int]) -> np.ndarray:
    """Compress void inference: 12 dims (3 players × 4 suits, no trump)
    
    Each dim = max(confirmed=1.0, suspected=0.5) probability
    """
    rep = np.zeros(12, dtype=np.float32)  # 3 others × 4 suits
    
    room = game.room
    trump_suit = room.now_color
    epoch_history = getattr(room, 'epoch_history', [])
    
    void_info = _infer_void_suits(epoch_history, player_id, trump_suit, room.now_level)
    
    others = [p for p in range(4) if p != player_id]
    for oi, other_pid in enumerate(others):
        pinfo = void_info.get(other_pid, {})
        for si, suit in enumerate(['a', 'b', 'c', 'd']):
            status = pinfo.get(suit, 0)
            if status == 'confirmed':
                rep[oi * 4 + si] = 1.0
            elif status == 'suspected':
                rep[oi * 4 + si] = 0.5
    
    return rep


# ═══════════════════════════════════════════
# 推断维度辅助函数
# ═══════════════════════════════════════════

# 副牌rank大小映射（value→rank顺序，越大越强）
_RANK_ORDER = {1:1, 2:2, 3:3, 4:4, 5:5, 6:6, 7:7, 8:8, 9:9, 10:10, 11:11, 12:12, 13:13}
# A=13, K=12, Q=11, J=10, 10=9, 9=8, ..., 2=1

def _infer_biggest_in_suit(hand_cts: Dict[str,int], played_cts: Dict[str,int], 
                            trump_suit: str) -> np.ndarray:
    """推断每个非主花色我是否有最大副牌 (4维)
    
    对每个副牌花色：我手牌最大rank > 所有未出该花色的最大rank → 1.0
    两副牌：同rank同花色2张，需要2张都在我手或已出才算控制
    """
    rep = np.zeros(4, dtype=np.float32)
    
    for si, suit in enumerate(['a', 'b', 'c', 'd']):
        if suit == trump_suit:
            continue  # 主牌不算副牌
        
        # 我手牌中该花色的rank→数量
        my_rank_count = {}  # {value: count}
        for ct, cnt in hand_cts.items():
            parts = ct.split('-')
            ct_suit = parts[2] if len(parts) > 2 else 'z'
            if ct_suit == suit:
                val = int(parts[1])
                my_rank_count[val] = my_rank_count.get(val, 0) + cnt
        
        # 已出牌中该花色的rank→数量
        played_rank_count = {}
        for ct, cnt in played_cts.items():
            parts = ct.split('-')
            ct_suit = parts[2] if len(parts) > 2 else 'z'
            if ct_suit == suit:
                val = int(parts[1])
                played_rank_count[val] = played_rank_count.get(val, 0) + cnt
        
        if not my_rank_count:
            continue  # 我没有该花色
        
        my_max_val = max(my_rank_count.keys())
        
        # 从最大rank往下检查：是否所有比我大的牌都在我手里或已出
        have_biggest = True
        for val in range(13, my_max_val, -1):  # 13=A, 12=K, ...
            total_in_deck = 2  # 两副牌，同rank同花色2张
            in_hand = my_rank_count.get(val, 0)
            played = played_rank_count.get(val, 0)
            if in_hand + played < total_in_deck:
                # 还有牌在别人手里，且比我大
                have_biggest = False
                break
        
        rep[si] = 1.0 if have_biggest else 0.0
    
    return rep


def _infer_suit_control(hand_cts: Dict[str,int], played_cts: Dict[str,int],
                         trump_suit: str) -> np.ndarray:
    """推断每个非主花色我方控制度 (4维)
    
    我手牌中前N大占全部未出的比例。连续值0~1。
    例如：♠A/K在我手，♠Q/J已出 → 控制=1.0
         ♠A在我手，♠K未出 → 控制=0.5
    """
    rep = np.zeros(4, dtype=np.float32)
    
    for si, suit in enumerate(['a', 'b', 'c', 'd']):
        if suit == trump_suit:
            continue
        
        # 我手牌中该花色各rank
        my_ranks = {}  # {value: count}
        for ct, cnt in hand_cts.items():
            parts = ct.split('-')
            ct_suit = parts[2] if len(parts) > 2 else 'z'
            if ct_suit == suit:
                val = int(parts[1])
                my_ranks[val] = my_ranks.get(val, 0) + cnt
        
        # 已出
        played_ranks = {}
        for ct, cnt in played_cts.items():
            parts = ct.split('-')
            ct_suit = parts[2] if len(parts) > 2 else 'z'
            if ct_suit == suit:
                val = int(parts[1])
                played_ranks[val] = played_ranks.get(val, 0) + cnt
        
        # 统计top-N控制度
        my_top_count = 0  # 我持有的大牌数
        total_top = 0     # 未出的大牌总数
        
        for val in range(13, 0, -1):  # A到2
            total = 2  # 两副
            in_hand = my_ranks.get(val, 0)
            played = played_ranks.get(val, 0)
            remaining = total - played
            if remaining > 0:
                total_top += remaining
                my_top_count += min(in_hand, remaining)
        
        if total_top > 0:
            rep[si] = my_top_count / total_top
    
    return rep


def _infer_teammate_trump_chance(hand_cts: Dict[str,int], played_cts: Dict[str,int],
                                   trump_suit: str, void_info: dict,
                                   player_id: int, bankers: List[int]) -> np.ndarray:
    """推断队友绝门后出该花色可让队友将吃 (4维)
    
    如果队友已确认绝了某花色，我出该花色队友可以垫牌/将吃
    void_info格式: {pid: {suit: 'confirmed'/'suspected'}}
    """
    rep = np.zeros(4, dtype=np.float32)
    
    if not void_info or not isinstance(void_info, dict):
        return rep
    
    # 找队友
    if player_id in bankers:
        teammate = [p for p in bankers if p != player_id]
    else:
        teammate = [p for p in range(4) if p not in bankers and p != player_id]
    
    if not teammate:
        return rep
    mate_pid = teammate[0]
    
    mate_info = void_info.get(mate_pid, {})
    
    for si, suit in enumerate(['a', 'b', 'c', 'd']):
        if suit == trump_suit:
            continue
        status = mate_info.get(suit, 0)
        if status == 'confirmed':
            rep[si] = 1.0
        elif status == 'suspected':
            rep[si] = 0.5
    
    return rep


def _infer_trump_risk(void_info: dict, trump_suit: str, 
                       lead_suit: str) -> float:
    """推断首引花色被对手将吃的风险 (1维)
    
    如果对手可能绝了首引花色，出该花色大牌可能被将吃
    void_info格式: {pid: {suit: 'confirmed'/'suspected'}}
    """
    if not void_info or lead_suit == 'none' or lead_suit == trump_suit:
        return 0.0
    
    max_risk = 0.0
    
    for pid, pinfo in void_info.items():
        status = pinfo.get(lead_suit, 0)
        if status == 'confirmed':
            max_risk = max(max_risk, 1.0)
        elif status == 'suspected':
            max_risk = max(max_risk, 0.5)
    
    return min(max_risk, 1.0)


def _infer_key_cards_played(played_cts: Dict[str,int], trump_suit: str) -> np.ndarray:
    """推断各花色关键牌(A/K)已出情况 (8维)
    
    4花色×2(A已出,K已出) — 帮助AI推断剩余牌力
    """
    rep = np.zeros(8, dtype=np.float32)
    
    for si, suit in enumerate(['a', 'b', 'c', 'd']):
        # 检查A已出几张
        a_ct = f'A-13-{suit}'
        a_played = played_cts.get(a_ct, 0)
        rep[si * 2] = a_played / 2.0  # 0/0.5/1.0
        
        # 检查K已出几张
        k_ct = f'K-12-{suit}'
        k_played = played_cts.get(k_ct, 0)
        rep[si * 2 + 1] = k_played / 2.0
    
    return rep


def _infer_safe_play(hand_cts: Dict[str,int], played_cts: Dict[str,int],
                      void_info: dict, trump_suit: str, player_id: int,
                      bankers: List[int]) -> np.ndarray:
    """推断每花色安全出牌信号 (4维)
    
    我有该花色大牌 + 对手不太可能将吃 → 安全出牌
    综合了biggest_in_suit和trump_risk
    void_info格式: {pid: {suit: 'confirmed'/'suspected'}}
    """
    biggest = _infer_biggest_in_suit(hand_cts, played_cts, trump_suit)
    
    rep = np.zeros(4, dtype=np.float32)
    
    for si, suit in enumerate(['a', 'b', 'c', 'd']):
        if suit == trump_suit:
            continue
        if biggest[si] < 0.5:
            continue  # 我没有最大牌
        
        # 检查对手将吃风险
        risk = 0.0
        if void_info and isinstance(void_info, dict):
            for pid, pinfo in void_info.items():
                if pid == player_id:
                    continue
                # 判断是否对手
                is_teammate = (pid in bankers and player_id in bankers) or \
                              (pid not in bankers and player_id not in bankers)
                if is_teammate:
                    continue  # 队友绝门不是风险
                status = pinfo.get(suit, 0)
                if status == 'confirmed':
                    risk = max(risk, 1.0)
                elif status == 'suspected':
                    risk = max(risk, 0.5)
        
        rep[si] = 1.0 - risk  # 风险低→安全
    
    return rep


def encode_obs_v13(game, player_id: int, bankers: List[int]) -> np.ndarray:
    """Encode observation for V13 — 224-dim encoding (compressed from 378)
    
    Layout:
    [0:54]     Hand card type counts (54)
    [54:57]    Trick has_played (3 bools)
    [57:60]    Trick rank strength (3, 压缩自3×54=162)
    [60:114]   Played card type counts (54)
    [114:118]  Trump suit one-hot (4)
    [118:119]  Level value /13 (1)
    [119:123]  Banker one-hot (4)
    [282:286]  Current player one-hot (4)
    [286:288]  Scores (2: xianjia/200, banker/200)
    --- base: 288 ---
    [288:292]  My suit presence (4)
    [292:293]  My trump count /27 (1)
    [293:298]  Lead suit one-hot (5)
    [298:302]  Current trick temp winner (4)
    [302:303]  Current trick score /30 (1)
    [303:307]  Each player score cards count/8 (4)
    [307:308]  Remaining score /200 (1)
    [308:309]  Is banker (1)
    [309:310]  My position relative to lead (1)
    [310:311]  Remaining tricks /26 (1)
    [311:312]  Teammate winning current trick (1)
    [312:324]  Void inference (12)
    --- void total: 324 ---
    [324:328]  Biggest in suit (4)
    [328:332]  Suit control (4)
    [332:336]  Teammate trump chance (4)
    [336:337]  Trump risk on lead (1)
    [337:345]  Key cards A/K played (8)
    [345:349]  Safe play signal (4)
    --- inference total: 349 ---
    [349:353]  Liangzhu player (4)
    [353:357]  Bottom picker (4)
    [357:360]  Hole cards info (3)
    [360:365]  Zhu power/baodi (5)
    --- liangzhu total: 365 ---
    [365:367]  My score cards count/value (2)
    [367:369]  Threshold distance baozhuang/duozhuang (2)
    [369:370]  Played zhu count /27 (1)
    [370:373]  Key zhu played: big_joker/small_joker/level (3)
    [373:374]  I have zhu liandui (1)
    [374:375]  Is last round (1)
    [375:376]  Koupai multiplier risk (1)
    [376:377]  Opponent void→zhu estimate (1)
    [377:378]  Liangzhu type strength (1)
    --- total: 378 ---
    """
    room = game.room
    epoch_history = getattr(room, 'epoch_history', [])  # 安全访问，rl_dmc/env可能未设置
    
    # ═══════ 1. Hand (54) ═══════
    player = room.players[player_id]
    hand_cards = player.cards_in_hand  # 手牌
    hand_rep = _encode_hand(hand_cards)
    hand_cts = _count_card_types(hand_cards)
    
    # ═══════ 2. Current trick (3+3=6) ═══════
    trick_has = np.zeros(3, dtype=np.float32)
    trick_ranks = np.zeros(3, dtype=np.float32)  # 每个位置出牌的rank强度(归一化0-1)
    
    pending_clear = getattr(room, '_pending_clear_epoch', False)
    if not pending_clear and room.epoch_cards:
        for i in range(min(3, len(room.epoch_cards))):
            ec_cards = room.epoch_cards[i]
            if ec_cards:
                trick_has[i] = 1.0
                # 取该位置出的牌的最大rank值(归一化)
                max_rank = 0
                for c in ec_cards:
                    ct = c.card_type
                    val = _RANK_VALUES.get(ct, 0)
                    if val > max_rank:
                        max_rank = val
                trick_ranks[i] = max_rank / 13.0  # 归一化到[0,1]
    
    trick_cards_rep = trick_ranks  # 3维 (原162维→3维)
    
    # ═══════ 3. Played cards (54) ═══════
    played_rep = _encode_played_cards(epoch_history, player_id, hand_cts)
    
    # ═══════ 4. Trump suit (4) ═══════
    trump_suit = room.now_color  # 'a','b','c','d'
    trump_rep = np.zeros(4, dtype=np.float32)
    si = _SUIT2IDX.get(trump_suit, -1)
    if 0 <= si < 4:
        trump_rep[si] = 1.0
    
    # ═══════ 5. Level value (1) ═══════
    level_val = 0.0
    try:
        level_str = room.now_level
        if isinstance(level_str, str):
            level_map = {'2':1,'3':2,'4':3,'5':4,'6':5,'7':6,'8':7,'9':8,'10':9,
                         'J':10,'Q':11,'K':12,'A':13,'w':14,'W':15}
            level_val = level_map.get(level_str, 0) / 13.0
    except Exception:
        pass
    level_rep = np.array([level_val], dtype=np.float32)
    
    # ═══════ 6. Banker one-hot (4) ═══════
    banker_rep = np.zeros(4, dtype=np.float32)
    for b in bankers:
        banker_rep[b] = 1.0
    
    # ═══════ 7. Current player one-hot (4) ═══════
    cur_rep = np.zeros(4, dtype=np.float32)
    cur_rep[player_id] = 1.0
    
    # ═══════ 8. Scores (2) ═══════
    score_now = room.score_now  # 闲家总分 (0-200+)
    if not isinstance(score_now, (int, float)):
        score_now = 0
    xianjia_score = score_now / 200.0
    # 视角无关：我方得分比 / 对方得分比
    # score_now=闲家累积分, 庄家分=200-score_now(近似)
    # 但墩中间score_now未含当前墩分，所以my+opp不一定=1（这是正常的）
    i_am_banker = player_id in bankers
    if i_am_banker:
        my_team_score = max(0, 1.0 - xianjia_score)
        opp_team_score = xianjia_score
    else:
        my_team_score = xianjia_score
        opp_team_score = max(0, 1.0 - xianjia_score)
    score_rep = np.array([my_team_score, opp_team_score], dtype=np.float32)
    
    # ═══════ 9. My suit presence (4) ═══════
    my_suit_rep = np.zeros(4, dtype=np.float32)
    for ct, cnt in hand_cts.items():
        suit = ct.split('-')[2] if len(ct.split('-')) > 2 else 'z'
        si = _SUIT2IDX.get(suit, -1)
        if 0 <= si < 4:
            my_suit_rep[si] = 1.0  # have at least one card of this suit
    
    # ═══════ 10. My trump count (1) ═══════
    trump_count = 0
    for ct, cnt in hand_cts.items():
        if _card_is_trump(ct, trump_suit, room.now_level):
            trump_count += cnt
    trump_count_rep = np.array([trump_count / 27.0], dtype=np.float32)
    
    # ═══════ 11. Lead suit (5) ═══════
    lead_suit_rep = np.zeros(5, dtype=np.float32)
    if room.epoch_cards and len(room.epoch_cards) > 0:
        lead_cards = room.epoch_cards[0]
        if lead_cards:
            lead_ct = lead_cards[0].card_type
            lead_suit = lead_ct.split('-')[2] if len(lead_ct.split('-')) > 2 else 'z'
            si = _SUIT2IDX.get(lead_suit, 4)
            lead_suit_rep[si] = 1.0
    
    # ═══════ 12. Current trick temp winner (4) ═══════
    temp_winner_rep = np.zeros(4, dtype=np.float32)
    if room.epoch_cards and len(room.epoch_cards) >= 1:
        # 遍历已出牌，找临时赢家
        try:
            from server.rules import compare_outcards
            best_idx = 0
            best_pid = room.epoch_players[0] if hasattr(room, 'epoch_players') and room.epoch_players else -1
            best_cards = room.epoch_cards[0]
            for i in range(1, len(room.epoch_cards)):
                cur_cards = room.epoch_cards[i]
                cur_pid = room.epoch_players[i] if hasattr(room, 'epoch_players') and i < len(room.epoch_players) else -1
                if compare_outcards(cur_cards, best_cards, room.now_level, room.now_color):
                    best_idx = i
                    best_pid = cur_pid
                    best_cards = cur_cards
            if 0 <= best_pid < 4:
                temp_winner_rep[best_pid] = 1.0
        except Exception:
            # fallback: 首出者为临时赢家
            if hasattr(room, 'epoch_players') and room.epoch_players:
                temp_winner_rep[room.epoch_players[0]] = 1.0
    
    # ═══════ 13. Current trick score value (1) ═══════
    trick_score = 0
    if not pending_clear and room.epoch_cards:
        for ec_cards in room.epoch_cards:
            for c in ec_cards:
                if c.name in ('5', '10', 'K'):
                    trick_score += {'5': 5, '10': 10, 'K': 10}[c.name]
    trick_score_rep = np.array([trick_score / 30.0], dtype=np.float32)
    
    # ═══════ 14. Each player's played score cards (4) ═══════
    player_score_played = np.zeros(4, dtype=np.float32)
    for trick in epoch_history:
        cards_list = trick.get('cards', [])
        players_list = trick.get('players', [])
        for ci, card_group in enumerate(cards_list):
            pid_trick = players_list[ci] if ci < len(players_list) else -1
            for c in card_group:
                if c.name in ('5', '10', 'K'):
                    if 0 <= pid_trick < 4:
                        player_score_played[pid_trick] += 1
    player_score_played /= 8.0  # normalize (max ~8 per player)
    
    # ═══════ 15. Remaining score (1) ═══════
    total_score_played = 0
    for trick in epoch_history:
        cards_list = trick.get('cards', [])
        for card_group in cards_list:
            for c in card_group:
                if c.name in ('5', '10', 'K'):
                    total_score_played += {'5': 5, '10': 10, 'K': 10}[c.name]
    remaining_score = max(0, 200 - total_score_played) / 200.0
    remaining_score_rep = np.array([remaining_score], dtype=np.float32)
    
    # ═══════ 16. Is banker (1) ═══════
    is_banker_rep = np.array([1.0 if player_id in bankers else 0.0], dtype=np.float32)
    
    # ═══════ 17. My position relative to lead (1) ═══════
    if room.epoch_cards:
        n_played = len(room.epoch_cards)
        my_position_val = n_played / 3.0  # 0=首出, 1/3=第二, 2/3=第三, 1=第四
    else:
        my_position_val = 0.0  # 首出
    my_pos_rep = np.array([my_position_val], dtype=np.float32)
    
    # ═══════ 18. Remaining tricks (1) ═══════
    # 总26轮（13轮×2副），减去已完成的
    completed_tricks = len(epoch_history)
    remaining_tricks = max(0, 26 - completed_tricks) / 26.0
    remaining_tricks_rep = np.array([remaining_tricks], dtype=np.float32)
    
    # ═══════ 19. Teammate winning (1) ═══════
    teammate_winning = 0.0
    teammate = [p for p in bankers if p != player_id][0] if player_id in bankers else \
               [p for p in [0,1,2,3] if p not in bankers and p != player_id]
    if isinstance(teammate, list):
        teammate = teammate[0] if teammate else -1
    if np.any(temp_winner_rep > 0):
        winner_idx = np.argmax(temp_winner_rep)
        if winner_idx == teammate:
            teammate_winning = 1.0
    teammate_winning_rep = np.array([teammate_winning], dtype=np.float32)
    
    # ═══════ 20. Void inference (12) ═══════
    void_rep = _get_void_info(game, player_id, bankers)
    
    # ═══════ 推断维度 (25维) ═══════
    # 计算已出牌的card_type计数（用于推断）
    played_cts = {}
    for trick in epoch_history:
        cards_list = trick.get('cards', [])
        for card_group in cards_list:
            for c in card_group:
                ct = c.card_type
                played_cts[ct] = played_cts.get(ct, 0) + 1
    
    # 获取void_info（绝门推断）
    void_info_dict = _infer_void_suits(epoch_history, player_id, trump_suit, room.now_level)
    
    # 21. 每花色我是否有最大副牌 (4)
    biggest_rep = _infer_biggest_in_suit(hand_cts, played_cts, trump_suit)
    
    # 22. 每花色副牌控制度 (4)
    control_rep = _infer_suit_control(hand_cts, played_cts, trump_suit)
    
    # 23. 队友绝门→出该花色队友可将吃 (4)
    mate_trump_rep = _infer_teammate_trump_chance(hand_cts, played_cts, trump_suit,
                                                     void_info_dict, player_id, bankers)
    
    # 24. 首引花色将吃风险 (1)
    lead_suit_str = 'none'
    if room.epoch_cards and len(room.epoch_cards) > 0:
        lead_cards = room.epoch_cards[0]
        if lead_cards:
            lead_ct = lead_cards[0].card_type
            lead_suit_str = lead_ct.split('-')[2] if len(lead_ct.split('-')) > 2 else 'none'
    trump_risk_rep = np.array([_infer_trump_risk(void_info_dict, trump_suit, lead_suit_str)],
                               dtype=np.float32)
    
    # 25. 关键牌(A/K)已出 (8)
    key_cards_rep = _infer_key_cards_played(played_cts, trump_suit)
    
    # 26. 每花色安全出牌信号 (4)
    safe_play_rep = _infer_safe_play(hand_cts, played_cts, void_info_dict,
                                       trump_suit, player_id, bankers)
    
    # ═══════ 亮主/吃牌/底牌/保底推断 (16维) ═══════
    
    # 27. 谁亮的主 (4) - 亮主者one-hot
    liangzhu_pid = getattr(room, 'liangzhu_player', -1)
    if liangzhu_pid is None:
        liangzhu_pid = -1
    liangzhu_rep = np.zeros(4, dtype=np.float32)
    if 0 <= liangzhu_pid < 4:
        liangzhu_rep[liangzhu_pid] = 1.0
    
    # 28. 谁吃的牌(拿底牌) (4) - 吃牌者one-hot
    picker_pid = getattr(room, 'bottom_picker', -1)
    if picker_pid is None:
        picker_pid = -1
    picker_rep = np.zeros(4, dtype=np.float32)
    if 0 <= picker_pid < 4:
        picker_rep[picker_pid] = 1.0
    
    # 29. 底牌信息 (3) - 底牌分值/40, 底牌主牌数/4, 底牌含对
    koupai_score = getattr(room, 'score_koupai', 0)
    hole_cards = getattr(room, 'hole_cards', [])
    hole_zhu_count = 0
    hole_has_pair = False
    hole_rank_counts = {}
    for c in hole_cards:
        if hasattr(c, 'is_zhu') and c.is_zhu(room.now_level, room.now_color):
            hole_zhu_count += 1
        if hasattr(c, 'rank'):
            r = c.rank
            hole_rank_counts[r] = hole_rank_counts.get(r, 0) + 1
    if any(v >= 2 for v in hole_rank_counts.values()):
        hole_has_pair = True
    hole_rep = np.array([
        koupai_score / 40.0,      # 底牌分值 (最多4×10=40)
        hole_zhu_count / 4.0,     # 底牌主牌数
        1.0 if hole_has_pair else 0.0,  # 底牌含对
    ], dtype=np.float32)
    
    # 30. 主牌实力/保底能力 (5) - 留大主牌保底的依据
    my_zhu_dui = 0   # 我的主牌对子数
    my_big_joker = 0  # 我的大王数
    my_small_joker = 0 # 我的小王数
    my_zhu_rank_max = 0  # 我的主牌最高rank
    for ct, count in hand_cts.items():
        if count <= 0:
            continue
        # 判断是否主牌
        parts = ct.split('-')
        if len(parts) >= 3:
            name, rank_str, color = parts[0], parts[1], parts[2]
            is_zhu = (color == trump_suit) or (name in ('w', 'W'))
            # 级牌也是主
            level_rank_map = {'2':2,'3':3,'4':4,'5':5,'6':6,'7':7,'8':8,
                              '9':9,'10':10,'J':11,'Q':12,'K':13,'A':14}
            if name == room.now_level:
                is_zhu = True
            if is_zhu:
                rank_val = int(rank_str) if rank_str.isdigit() else level_rank_map.get(name, 0)
                if name == 'W':
                    my_big_joker += count
                    rank_val = 16
                elif name == 'w':
                    my_small_joker += count
                    rank_val = 15
                my_zhu_rank_max = max(my_zhu_rank_max, rank_val)
                if count >= 2:
                    my_zhu_dui += 1
    
    # 我方是否吃了底牌（庄家方吃=我需保底, 闲家方吃=对手需保底）
    i_am_banker = player_id in bankers
    my_team_picked = (picker_pid in bankers) if i_am_banker else (picker_pid not in bankers)
    
    # 保底风险：底牌分值 × 我方吃牌 / 40 (我方吃高分别牌则保底压力大)
    baodi_risk = (koupai_score / 40.0) if my_team_picked else 0.0
    
    zhu_power_rep = np.array([
        my_zhu_dui / 5.0,           # 主牌对子数 (升级里5对主对很强了)
        my_big_joker / 2.0,         # 大王数
        my_small_joker / 2.0,       # 小王数
        my_zhu_rank_max / 16.0,     # 主牌最高rank
        baodi_risk,                  # 保底风险
    ], dtype=np.float32)
    
    # ═══════ 32. 我手中分牌数量和分值 (2) ═══════
    # 规则：先手绝不出分牌(66%被收走)，必须知道手中有多少分要保护
    my_score_card_count = 0   # 5/10/K 张数
    my_score_value = 0        # 5=5分, 10/K=10分
    for ct, count in hand_cts.items():
        if count <= 0:
            continue
        parts = ct.split('-')
        if len(parts) >= 3:
            name = parts[0]
            if name == '5':
                my_score_card_count += count
                my_score_value += count * 5
            elif name in ('10', 'K'):
                my_score_card_count += count
                my_score_value += count * 10
    my_score_rep = np.array([
        my_score_card_count / 12.0,   # 分牌张数(最多4×3=12张)
        my_score_value / 100.0,       # 分值(5×4+10×8=100)
    ], dtype=np.float32)
    
    # ═══════ 33. 闲家得分到关键阈值距离 (2) ═══════
    # 80分=保庄线, 120分=夺庄线, 策略完全不同
    xian_score = score_now  # 闲家当前得分
    dist_to_baozhuang = max(0.0, 80 - xian_score) / 80.0   # 离保庄线距离(0=已过)
    dist_to_duozhuang = max(0.0, 120 - xian_score) / 120.0  # 离夺庄线距离(0=已过)
    threshold_rep = np.array([
        dist_to_baozhuang,
        dist_to_duozhuang,
    ], dtype=np.float32)
    
    # ═══════ 34. 已出主牌数 (1) ═══════
    # 推断对手主牌余量→是否还敢出主牌争控
    played_zhu_count = 0
    for ct, count in played_cts.items():
        if count <= 0:
            continue
        parts = ct.split('-')
        if len(parts) >= 3:
            name, rank_str, color = parts[0], parts[1], parts[2]
            is_zhu = (color == trump_suit) or (name in ('w', 'W'))
            if name == room.now_level:
                is_zhu = True
            if name in FIXED_ZHU_NAMES:
                is_zhu = True
            if is_zhu:
                played_zhu_count += count
    played_zhu_rep = np.array([played_zhu_count / 27.0], dtype=np.float32)  # 27张主牌
    
    # ═══════ 35. 王/级牌已出数 (3) ═══════
    # 大王最强, 小王次强, 级牌第三; 知道出了几张=知道谁还有
    played_big_joker = played_cts.get('W-15-z', 0)
    played_small_joker = played_cts.get('w-14-z', 0)
    played_level_count = 0
    for ct, count in played_cts.items():
        if count <= 0:
            continue
        parts = ct.split('-')
        if len(parts) >= 3 and parts[0] == room.now_level:
            played_level_count += count
    key_zhu_rep = np.array([
        played_big_joker / 2.0,      # 大王已出/2
        played_small_joker / 2.0,    # 小王已出/2
        played_level_count / 8.0,    # 级牌已出/8(4花色×2)
    ], dtype=np.float32)
    
    # ═══════ 36. 我有主连对 (1) ═══════
    # 主连对是最强先手牌型, 规则特别强调
    my_zhu_liandui = 0
    for ct, count in hand_cts.items():
        if count <= 0 or count < 2:
            continue
        parts = ct.split('-')
        if len(parts) >= 3:
            name, rank_str, color = parts[0], parts[1], parts[2]
            is_zhu = (color == trump_suit) or (name in ('w', 'W'))
            if name == room.now_level:
                is_zhu = True
            if is_zhu and count >= 2:
                # 检查是否有连续的rank形成连对(简化：标记有≥2对主牌)
                my_zhu_liandui = 1.0
                break
    zhu_liandui_rep = np.array([my_zhu_liandui], dtype=np.float32)
    
    # ═══════ 37. 是否最后一轮 (1) ═══════
    # 最后一轮=扣底翻倍风险, 策略完全不同
    # 手牌数为0→本局已结束; 手牌数=本轮出牌数→最后一轮
    my_hand_total = sum(hand_cts.values())
    cards_per_play = len(room.epoch_players) if room.epoch_players else 1  # 每人出几张
    is_last_round = 1.0 if (0 < my_hand_total <= cards_per_play) else 0.0
    last_round_rep = np.array([is_last_round], dtype=np.float32)
    
    # ═══════ 38. 底牌扣底风险倍数 (1) ═══════
    # 最后一轮闲家赢+有主牌→倍数=ceil(主牌数/2), 底牌分×倍数=实际风险
    # 非最后一轮或我方吃底→风险0; 对方吃底+最后一轮→koupai_score×max_possible_multiplier/80
    opponent_team_picked = not my_team_picked
    koupai_multiplier_risk = 0.0
    if opponent_team_picked and koupai_score > 0:
        # 最大可能倍数3 (6张主牌时), 风险=koupai_score×3/200
        koupai_multiplier_risk = (koupai_score * 3.0) / 200.0
    koupai_risk_rep = np.array([koupai_multiplier_risk], dtype=np.float32)
    
    # ═══════ 39. 对手绝门主牌余量推断 (1) ═══════
    # 对手绝门→可能有很多主牌, 出副牌要小心
    opponent_void_zhu_est = 0.0
    for pid in range(4):
        if (pid in bankers) == i_am_banker:
            continue  # skip teammate and self
        # 对手已确认绝门的花色数
        pinfo = void_info_dict.get(pid, {})
        opp_void_count = sum(1 for s in ['a','b','c','d'] if pinfo.get(s, 0) == 'confirmed')
        if opp_void_count > 0:
            # 绝门越多→越多副牌换成主牌→主牌更多
            # 4花色绝2门≈多6-8张主牌, 绝3门≈多10+张
            opponent_void_zhu_est = max(opponent_void_zhu_est, opp_void_count / 4.0)
    opp_zhu_est_rep = np.array([opponent_void_zhu_est], dtype=np.float32)
    
    # ═══════ 40. 亮主类型强度 (1) ═══════
    # 多连对亮主=主牌很强, 单对亮主=可能弱
    liangzhu_type_str = getattr(room, 'liangzhu_type', '') or ''
    liangzhu_strength = 0.0
    if liangzhu_type_str:
        type_strength = {'duolian': 1.0, 'threeking': 0.85, 'shuanglian': 0.7, 'danlian': 0.4}
        liangzhu_strength = type_strength.get(liangzhu_type_str, 0.0)
    liangzhu_str_rep = np.array([liangzhu_strength], dtype=np.float32)
    
    # ═══════ 41. 当前墩是否有人将吃 (1) ═══════
    # 将吃=首引副牌+跟牌者出主牌，频率33.7%，极重要的出牌信号
    ruff_flag = 0.0
    if room.epoch_cards and len(room.epoch_cards) >= 2:
        first_cards = room.epoch_cards[0]
        if first_cards:
            first_ct = first_cards[0].card_type
            first_suit = first_ct.split('-')[2] if len(first_ct.split('-')) > 2 else 'z'
            # 首引是副牌
            if first_suit != 'z' and not _card_is_trump(first_ct, trump_suit, room.now_level):
                for i in range(1, len(room.epoch_cards)):
                    play = room.epoch_cards[i]
                    if play:
                        for c in play:
                            if _card_is_trump(c.card_type, trump_suit, room.now_level):
                                ruff_flag = 1.0
                                break
                    if ruff_flag > 0:
                        break
    ruff_rep = np.array([ruff_flag], dtype=np.float32)
    
    # ═══════ 42. 队友是否已在墩中出牌 (1) ═══════
    # 队友已出→他知道墩的形势；队友未出→可能出更大
    teammate_played_flag = 0.0
    if room.epoch_cards and room.epoch_players:
        if teammate in room.epoch_players:
            teammate_played_flag = 1.0
    teammate_played_rep = np.array([teammate_played_flag], dtype=np.float32)
    
    # ═══════ 43. 墩内出牌者身份 (2) ═══════
    # 位置0/1的出牌者是队友(1)还是对手(0)
    trick_ally_rep = np.zeros(2, dtype=np.float32)
    if room.epoch_cards and room.epoch_players:
        for pos in range(min(2, len(room.epoch_players))):
            pid_played = room.epoch_players[pos]
            if pid_played == teammate:
                trick_ally_rep[pos] = 1.0
    
    # ═══════ 44. 对手确认缺门花色数 (1) ═══════
    # 汇总绝门推断：多少花色被至少1个对手确认缺→指导将吃
    opp_void_suits = 0
    opponents = [p for p in range(4) if p != player_id and p != teammate]
    for suit in ['a', 'b', 'c', 'd']:
        for opp in opponents:
            if opp in void_info_dict and suit in void_info_dict[opp]:
                if void_info_dict[opp][suit] == 'confirmed':
                    opp_void_suits += 1
                    break  # 该花色有1个对手确认即可
    opp_void_count_rep = np.array([opp_void_suits / 4.0], dtype=np.float32)
    
    # ═══════ Concatenate ═══════
    obs = np.concatenate([
        hand_rep,                          # [0:54]
        trick_has,                         # [54:57]
        trick_cards_rep,                   # [57:219]
        played_rep,                        # [219:273]
        trump_rep,                         # [273:277]
        level_rep,                         # [277:278]
        banker_rep,                        # [278:282]
        cur_rep,                           # [282:286]
        score_rep,                         # [286:288]
        my_suit_rep,                       # [288:292]
        trump_count_rep,                   # [292:293]
        lead_suit_rep,                     # [293:298]
        temp_winner_rep,                   # [298:302]
        trick_score_rep,                   # [302:303]
        player_score_played,               # [303:307]
        remaining_score_rep,               # [307:308]
        is_banker_rep,                     # [308:309]
        my_pos_rep,                        # [309:310]
        remaining_tricks_rep,              # [310:311]
        teammate_winning_rep,              # [311:312]
        void_rep,                          # [312:324]
        # --- 推断维度 ---
        biggest_rep,                       # [324:328]
        control_rep,                       # [328:332]
        mate_trump_rep,                    # [332:336]
        trump_risk_rep,                    # [336:337]
        key_cards_rep,                     # [337:345]
        safe_play_rep,                     # [345:349]
        # --- 亮主/吃牌/底牌/保底 ---
        liangzhu_rep,                      # [349:353]
        picker_rep,                        # [353:357]
        hole_rep,                          # [357:360]
        zhu_power_rep,                     # [360:365]
        # --- 新增策略维度 ---
        my_score_rep,                      # [365:367]  分牌数/分值
        threshold_rep,                     # [367:369]  保庄/夺庄阈值距离
        played_zhu_rep,                    # [369:370]  已出主牌数
        key_zhu_rep,                       # [370:373]  王/级牌已出
        zhu_liandui_rep,                   # [373:374]  我有主连对
        last_round_rep,                    # [374:375]  是否最后一轮
        koupai_risk_rep,                   # [375:376]  扣底风险倍数
        opp_zhu_est_rep,                   # [376:377]  对手绝门主牌推断
        liangzhu_str_rep,                  # 亮主类型强度
        # --- 新增关键维度 ---
        ruff_rep,                          # 当前墩是否有人将吃
        teammate_played_rep,               # 队友是否已在墩中出牌
        trick_ally_rep,                    # 墩内位置0/1出牌者身份(队友=1/对手=0)
        opp_void_count_rep,               # 对手确认缺门花色数
    ])
    
    return obs


# ═══════════════════════════════════════════
# Legal action mask: 54-dim (one per card type)
# ═══════════════════════════════════════════
def get_legal_action_mask_108(game, player_id: int) -> np.ndarray:
    """Get 108-dim legal action mask: [0:54]=单牌, [54:108]=对子
    
    Returns: 108-dim binary vector
    """
    mask = np.zeros(NUM_CARD_TYPES * 2, dtype=np.float32)
    actions = game.get_legal_actions(player_id)
    for action_name, card_ids, onehot in actions:
        is_pair = len(card_ids) == 2
        # Get card type for first card (pair has same type)
        for cid in card_ids[:1]:
            for ct, ids in _CARD_TYPE_TO_IDS.items():
                if cid in ids:
                    ct_idx = _CT2IDX[ct]
                    if is_pair:
                        mask[NUM_CARD_TYPES + ct_idx] = 1.0  # 对子位
                    else:
                        mask[ct_idx] = 1.0  # 单牌位
                    break
    return mask


def action_idx_to_action108(action_idx: int, legal_actions) -> int:
    """Convert game action index to 108-dim action index
    
    Args:
        action_idx: index into legal_actions list
        legal_actions: list of (name, card_ids, onehot) tuples
    
    Returns:
        108-dim action index (0-53=单牌, 54-107=对子), or -1 if invalid
    """
    if action_idx < 0 or action_idx >= len(legal_actions):
        return -1
    card_ids = legal_actions[action_idx][1]
    is_pair = len(card_ids) == 2
    for cid in card_ids[:1]:
        for ct, ids in _CARD_TYPE_TO_IDS.items():
            if cid in ids:
                ct_idx = _CT2IDX[ct]
                return NUM_CARD_TYPES + ct_idx if is_pair else ct_idx
    return -1


def action108_to_action_idx(action108: int, legal_actions) -> int:
    """Convert 108-dim action index to game action index
    
    Args:
        action108: 108-dim action index (0-53=单牌, 54-107=对子)
        legal_actions: list of (name, card_ids, onehot) tuples
    
    Returns:
        action index into legal_actions, or 0 if not found
    """
    is_pair = action108 >= NUM_CARD_TYPES
    ct_idx = action108 - NUM_CARD_TYPES if is_pair else action108
    
    target_ct = _IDX2CT.get(ct_idx)
    if target_ct is None:
        return 0
    target_ids = set(_CARD_TYPE_TO_IDS[target_ct])
    
    for i, (name, card_ids, onehot) in enumerate(legal_actions):
        action_is_pair = len(card_ids) == 2
        if action_is_pair != is_pair:
            continue
        if any(cid in target_ids for cid in card_ids):
            return i
    return 0  # fallback


# Backward-compatible aliases
get_legal_action_mask_54 = get_legal_action_mask_108  # deprecated name
action_idx_to_card_type_idx = action_idx_to_action108  # deprecated name
card_type_idx_to_action_idx = action108_to_action_idx  # deprecated name


# ═══════════════════════════════════════════
# Convenience: obs dimension constant
# ═══════════════════════════════════════════
OBS_DIM_V13 = 224  # total obs dimension for V13 (219+5: ruff/teammate_played/trick_ally×2/opp_void_count)
ACTION_DIM_V13 = 108  # 54单牌 + 54对子
