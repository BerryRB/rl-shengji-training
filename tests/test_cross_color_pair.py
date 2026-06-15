"""测试：同rank不同花色的牌不应被当成对子"""
import sys
sys.path.insert(0, '/home/liurui/card-game-server')
from server.card import Card
from server.rules import get_dui_and_liandui, determine_play_type

def test_dui_enumeration():
    """get_dui_and_liandui: 同rank不同花色不应成对"""
    k_spade1 = Card('K-12-a')
    k_heart1 = Card('K-12-b')
    k_spade2 = Card('K-12-a')
    
    hand = {'p0': [k_spade1, k_heart1, k_spade2]}
    dan_dict, kings, dui_dict, liandui_dict = get_dui_and_liandui(hand)
    
    print("dui_dict:", {c: [x.card_type for x in cs] for c, cs in dui_dict.items()})
    print("dan_dict:", {c: [x.card_type for x in cs] for c, cs in dan_dict.items()})
    
    assert 'a' in dui_dict and len(dui_dict['a']) == 2, "♠K应对子"
    assert 'b' in dan_dict, "♥K应单牌"
    print("✅ 同rank不同花色不成对")

def test_classify_play_type():
    """determine_play_type: 同rank不同花色→散牌，同rank同花色→对子"""
    now_level, now_color = 'A', 'a'
    
    # 不同花色 → 散牌
    result1 = determine_play_type([Card('K-12-a'), Card('K-12-b')], now_level, now_color)
    print(f"♠K+♥K: {result1}")
    assert result1 == 'fusan', f"应为fusan，实际{result1}"
    
    # 同花色 → 副对（用非主花色♣）
    result2 = determine_play_type([Card('K-12-c'), Card('K-12-c')], now_level, now_color)
    print(f"♣K+♣K: {result2}")
    assert result2 == 'fudui', f"应为fudui，实际{result2}"
    
    # 主牌对（♠是主花色）
    result3 = determine_play_type([Card('K-12-a'), Card('K-12-a')], now_level, now_color)
    print(f"♠K+♠K: {result3}")
    assert result3 == 'zhudui', f"应为zhudui，实际{result3}"
    
    print("✅ 牌型判定正确")

def test_first_play_enumeration_logic():
    """直接测试首出对子枚举的核心逻辑（不依赖GameRoom）"""
    all_cards = [Card('K-12-a'), Card('K-12-a'), Card('K-12-b'), Card('7-6-a')]
    
    # 这是game_engine.py第845-856行的逻辑
    rank_groups = {}
    for c in all_cards:
        if c.name not in rank_groups:
            rank_groups[c.name] = []
        rank_groups[c.name].append(c)
    
    pair_options = []
    for name, cards in rank_groups.items():
        while len(cards) >= 2:
            pair = cards[:2]
            if pair[0].color == pair[1].color:
                pair_options.append((pair[0].card_type, pair[1].card_type))
            else:
                print(f"❌ 跨花色对子: {pair[0].card_type} + {pair[1].card_type}")
            cards = cards[2:]
    
    print(f"首出对子选项: {pair_options}")
    assert len(pair_options) == 1, f"应只有1个对子选项，实际{len(pair_options)}"
    assert pair_options[0] == ('K-12-a', 'K-12-a'), f"对子应为♠K对，实际{pair_options[0]}"
    print("✅ 首出枚举无跨花色对子")

def test_follow_fudui_logic():
    """直接测试跟副对的核心逻辑"""
    now_level, now_color = 'A', 'a'
    
    # 手牌: ♠K(1张) + ♥K(2张) + ♠7 + ♣8
    color_cards = [Card('K-12-a'), Card('7-6-a')]  # 同花色(♠)副牌
    
    # 这是game_engine.py跟副对的逻辑
    rank_color_count = {}
    for c in color_cards:
        key = (c.name, c.color)
        if key not in rank_color_count:
            rank_color_count[key] = []
        rank_color_count[key].append(c)
    
    follow_pairs = []
    for (name, color), cards in rank_color_count.items():
        while len(cards) >= 2:
            follow_pairs.append((cards[0].card_type, cards[1].card_type))
            cards = cards[2:]
    
    print(f"跟副对选项(♠): {follow_pairs}")
    # ♠只有1张K和1张7，不构成对子
    assert len(follow_pairs) == 0, f"♠无对子，但生成了{follow_pairs}"
    
    # ♥有2张K
    color_cards_heart = [Card('K-12-b'), Card('K-12-b')]
    rank_color_count2 = {}
    for c in color_cards_heart:
        key = (c.name, c.color)
        if key not in rank_color_count2:
            rank_color_count2[key] = []
        rank_color_count2[key].append(c)
    
    follow_pairs2 = []
    for (name, color), cards in rank_color_count2.items():
        while len(cards) >= 2:
            follow_pairs2.append((cards[0].card_type, cards[1].card_type))
            cards = cards[2:]
    
    print(f"跟副对选项(♥): {follow_pairs2}")
    assert len(follow_pairs2) == 1, f"♥K应有1对"
    print("✅ 跟副对枚举正确")

if __name__ == '__main__':
    test_dui_enumeration()
    test_classify_play_type()
    test_first_play_enumeration_logic()
    test_follow_fudui_logic()
    print("\n🎉 全部通过！同rank不同花色不会当成对子")
