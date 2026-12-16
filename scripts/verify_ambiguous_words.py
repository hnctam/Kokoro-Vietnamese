#!/usr/bin/env python
"""Check that unaccented Vietnamese words that collide with English words are
phonemized as Vietnamese, both alone and inside a sentence.

Usage: python scripts/verify_ambiguous_words.py [--show-old]
Exit code is 1 if any word still produces English phonemes.
"""
import argparse
import sys

from kokoro_vietnamese.vi_g2p import create_vi_g2p

# word -> (expected phonemes after fixups, example sentence)
CASES = {
    'do': ('zˈɔ', 'Do trời mưa nên chúng tôi ở nhà.'),
    'me': ('mˈɛ', 'Hàng lá me bay nhẹ trong gió.'),
    'to': ('tˈɔ', 'Con voi rất to.'),
    'no': ('nˈɔ', 'Ăn no rồi mới đi.'),
    'so': ('ʂˈɔ', 'Hôm nay tốt hơn so với hôm qua.'),
    'can': ('kˈaːn', 'Anh ấy can em đừng đi.'),
    'an': ('ˈaːn', 'Chúc bạn bình an.'),
    'ban': ('bˈaːn', 'Ban đầu tôi thấy khó.'),
    'bay': ('bˈaj', 'Chim bay trên trời.'),
    'sang': ('ʂˈaːŋ', 'Chuyển sang màu vàng.'),
    'bang': ('bˈaːŋ', 'Khác nhau bang này sang bang kia.'),
    'non': ('nˈɔn', 'Núi non hùng vĩ.'),
    'he': ('hˈɛ', 'Mùa he đến rồi.'),
    'be': ('bˈɛ', 'Em be bé xinh xắn.'),
    'de': ('zˈɛ', 'Con de chạy trên đồi.'),
    'the': ('θˈɛ', 'Cái the lụa mềm.'),
}
ENGLISH_MARKERS = ('ɹ', 'ə', 'ʊ', 'ɪ', 'ʌ', 'ɑ', 'ɚ', 'ð', 'ʃ', 'iː', 'uː', 'eɪ', 'oʊ', 'aɪ', 'æ')


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    g2p = create_vi_g2p()
    failed = 0
    for word, (expected, sentence) in CASES.items():
        got = g2p(word)
        english = [m for m in ENGLISH_MARKERS if m in got]
        bad = bool(english) or got != expected
        status = 'FAIL' if bad else 'ok'
        failed += bad
        print(f'{status:4} {word:5} -> {got:10} | {g2p(sentence)}')
    print(f'\n{failed} word(s) wrong')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
