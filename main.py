from collections import Counter, defaultdict
from pathlib import Path
import re
import time as t

SPLIT_CHARS_PATTERN = re.compile(r"[\r\n、。！？!?　・「」『』【】（）()“”■／/ ]+")

"""指定ディレクトリ内の全テキストファイルを読み込み、改行や句読点・括弧で分割して返す。"""
def load_and_split_texts(texts_dir: str | Path = "texts") -> list[str]:
    text_chunks: list[str] = []
    for file_path in sorted(Path(texts_dir).iterdir()):
        if file_path.is_file():
            raw_text = file_path.read_text(encoding="utf-8")
            text_chunks.extend(
                chunk for chunk in SPLIT_CHARS_PATTERN.split(raw_text) if chunk
            )
    return text_chunks


"""指定長範囲の頻出 N-gram を抽出し、{長さ: {N-gram: 出現回数}} の辞書で返す。

ある長さ n で頻出しなかった開始位置は長さ n+1 でも頻出しないため、
次の長さの探索対象から除外して高速化している。
"""
def extract_frequent_ngrams_by_length(
    texts: list[str],
    min_length: int = 2,
    max_length: int = 10,
    count_threshold: int = 200,
) -> defaultdict[int, dict[str, int]]:

    ngrams_by_length: defaultdict[int, dict[str, int]] = defaultdict(dict)
    active_positions_per_text: list[tuple[str, range | list[int]]] = [
        (text, range(len(text) - min_length + 1))
        for text in texts
        if len(text) >= min_length
    ]

    for length in range(min_length, max_length + 1):
        ngram_counts: Counter[str] = Counter()
        for text, start_positions in active_positions_per_text:
            ngram_counts.update(
                text[start : start + length] for start in start_positions
            )

        frequent_ngrams = {
            ngram: count
            for ngram, count in ngram_counts.items()
            if count > count_threshold
        }
        if not frequent_ngrams:
            break

        ngrams_by_length[length] = frequent_ngrams

        if length < max_length:
            next_active_positions: list[tuple[str, list[int]]] = []
            for text, start_positions in active_positions_per_text:
                max_next_start = len(text) - length
                next_positions = [
                    start
                    for start in start_positions
                    if start < max_next_start
                    and text[start : start + length] in frequent_ngrams
                ]
                if next_positions:
                    next_active_positions.append((text, next_positions))

            active_positions_per_text = next_active_positions
            if not active_positions_per_text:
                break

    return ngrams_by_length


"""1文字ずれて重なる N-gram 同士（例: "hell" + "ello" -> "hello"）を結合する。

Returns:
    (結合されずに残った N-gram 辞書, 新たに結合された長さ n+1 の N-gram 辞書)
"""
def merge_overlapping_ngrams(
    current_ngrams: dict[str, int],
    next_length_ngrams: dict[str, int],
    texts: list[str],
    count_threshold: int,
    max_count_diff: int = 30,
    use_precomputed_counts: bool = True,
) -> tuple[dict[str, int], dict[str, int]]:

    if len(current_ngrams) <= 1 or len(next(iter(current_ngrams))) <= 1:
        return dict(current_ngrams), {}

    # 先頭 (n-1) 文字でグループ化し、重なり候補を高速に引けるようにする
    ngrams_by_prefix: defaultdict[str, list[tuple[str, int]]] = defaultdict(list)
    for ngram, count in current_ngrams.items():
        ngrams_by_prefix[ngram[:-1]].append((ngram, count))

    used_ngrams: set[str] = set()
    merged_ngrams: dict[str, int] = {}

    for left_ngram, left_count in current_ngrams.items():
        overlap_key = left_ngram[1:]
        for right_ngram, right_count in ngrams_by_prefix.get(overlap_key, ()):
            if left_ngram == right_ngram or abs(left_count - right_count) > max_count_diff:
                continue

            merged_ngram = left_ngram + right_ngram[-1]
            if use_precomputed_counts:
                merged_count = next_length_ngrams.get(merged_ngram, 0)
            else:
                merged_count = sum(text.count(merged_ngram) for text in texts)

            if merged_count > count_threshold:
                merged_ngrams[merged_ngram] = merged_count
                used_ngrams.update((left_ngram, right_ngram))

    unmerged_ngrams = {
        ngram: count
        for ngram, count in current_ngrams.items()
        if ngram not in used_ngrams
    }
    return unmerged_ngrams, merged_ngrams


"""短い N-gram から順に重なり結合を繰り返し、最終的な {語句: 出現回数} 辞書を返す。"""
def merge_ngrams_iteratively(
    ngrams_by_length: defaultdict[int, dict[str, int]],
    texts: list[str],
    min_length: int,
    precomputed_max_length: int,
    count_threshold: int,
    max_count_diff: int,
) -> dict[str, int]:

    current_length = min_length
    while ngrams_by_length and current_length <= max(ngrams_by_length):
        current_ngrams = ngrams_by_length.get(current_length)
        if current_ngrams and len(current_ngrams) > 1:
            unmerged_ngrams, merged_ngrams = merge_overlapping_ngrams(
                current_ngrams=current_ngrams,
                next_length_ngrams=ngrams_by_length.get(current_length + 1, {}),
                texts=texts,
                count_threshold=count_threshold,
                max_count_diff=max_count_diff,
                use_precomputed_counts=(current_length < precomputed_max_length),
            )

            if unmerged_ngrams:
                ngrams_by_length[current_length] = unmerged_ngrams
            else:
                del ngrams_by_length[current_length]

            if merged_ngrams:
                ngrams_by_length[current_length + 1].update(merged_ngrams)

        current_length += 1

    return {
        ngram: count
        for ngrams in ngrams_by_length.values()
        for ngram, count in ngrams.items()
    }


"""対話型で入力された文字列を含む語句を word_counts から検索して表示する。"""
def _is_hiragana_char(char: str) -> bool:
    return len(char) == 1 and "\u3040" <= char <= "\u309f"


def _is_katakana_char(char: str) -> bool:
    return len(char) == 1 and (
        "\u30a0" <= char <= "\u30ff" or "\uff65" <= char <= "\uff9f"
    )


def _is_katakana_word(word: str) -> bool:
    return bool(word) and all(_is_katakana_char(ch) for ch in word)


"""「共通単語+1文字」または「1文字+共通単語」の語句を共通単語にまとめる。

例:
    - 「私は」「私を」「私の」 -> 「私」
    - 「あなたは」「あなたを」「あなたの」 -> 「あなた」
    - 「と同じ」「も同じ」 -> 「同じ」

長い語句から順に処理し、同じ共通単語を持つ語句が min_variants 件以上
存在する場合に、1文字を削った共通単語へ集約する。
すでに多くの派生語を集約した語幹が、より弱い候補に過剰分解されることも防ぐ。
全体がカタカナの語句（「ランチ」「ランク」等）は誤分解を防ぐため集約対象から除外し、そのまま残す。
"""
def consolidate_affix_variants(
    word_counts: dict[str, int],
    texts: list[str] | None = None,
    min_stem_length: int = 1,
    min_variants: int = 2,
) -> dict[str, int]:
    consolidated = dict(word_counts)
    if not consolidated:
        return consolidated

    absorbed_variant_counts: defaultdict[str, int] = defaultdict(int)
    max_word_length = max(len(word) for word in consolidated)

    for length in range(max_word_length, min_stem_length, -1):
        words_of_length = [
            word
            for word in consolidated
            if len(word) == length and not _is_katakana_word(word)
        ]
        if not words_of_length:
            continue

        # 末尾1文字削除 ("suffix": 共通単語+1文字) と
        # 先頭1文字削除 ("prefix": 1文字+共通単語) を方向ごとに分けて集計する
        variants_by_group: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
        for word in words_of_length:
            variants_by_group[(word[:-1], "suffix")].add(word)
            variants_by_group[(word[1:], "prefix")].add(word)

        valid_groups = {
            group: variants
            for group, variants in variants_by_group.items()
            if len(variants) >= min_variants and not _is_hiragana_char(group[0])
        }
        if not valid_groups:
            continue

        def group_score(group: tuple[str, str]) -> tuple[bool, int, int]:
            stem, _ = group
            variants = valid_groups[group]
            total_count = sum(consolidated[w] for w in variants)
            return (stem in consolidated, len(variants), total_count)

        # 各語句が先頭削除・末尾削除の両方に該当する場合は、より強い候補1つに割り当てる
        assigned_variants: defaultdict[tuple[str, str], list[str]] = defaultdict(list)
        for word in words_of_length:
            candidate_groups = [
                group
                for group in ((word[:-1], "suffix"), (word[1:], "prefix"))
                if group in valid_groups
                and len(valid_groups[group]) > absorbed_variant_counts[word]
            ]
            if not candidate_groups:
                continue
            best_group = max(candidate_groups, key=group_score)
            assigned_variants[best_group].append(word)

        for (stem, _), variants in assigned_variants.items():
            # 競合解決の結果、実際に割り当てられた件数が min_variants 未満ならまとめない
            if len(variants) < min_variants:
                continue

            variant_count_sum = sum(consolidated.pop(word) for word in variants)
            if stem not in consolidated:
                if texts is not None:
                    consolidated[stem] = sum(text.count(stem) for text in texts)
                else:
                    consolidated[stem] = variant_count_sum
            absorbed_variant_counts[stem] += len(variants)

    return consolidated


"""2文字のひらがなのみで構成される語句を辞書から削除して返す。"""
def remove_two_char_hiragana_words(word_counts: dict[str, int]) -> dict[str, int]:
    return {
        word: count
        for word, count in word_counts.items()
        if not (len(word) == 2 and all(_is_hiragana_char(ch) for ch in word))
    }


def interactive_search(word_counts: dict[str, int]) -> None:
    print(f"抽出された語句数: {len(word_counts)} 件")
    print("検索したい文字列を入力してください（空入力または 'q' で終了）。")

    while True:
        try:
            query = input("\n検索> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n終了します。")
            break

        if not query or query.lower() == "q":
            print("終了します。")
            break

        matches = sorted(
            ((word, count) for word, count in word_counts.items() if query in word),
            key=lambda item: (-item[1], item[0]),
        )

        if not matches:
            print(f"'{query}' に一致する語句は見つかりませんでした。")
            continue

        print(f"'{query}' に一致: {len(matches)} 件")
        for word, count in matches:
            print(f"  {word}: {count}")


def main() -> None:
    # texts = load_and_split_texts("text-data/all-texts")
    # texts = load_and_split_texts("text-data/aozora-all-novel-texts")
    # texts = load_and_split_texts("text-data/novel-texts")
    # texts = load_and_split_texts("text-data/org-texts")
    texts = load_and_split_texts("text-data/news-texts")

    min_ngram_length = 2        # ngramで区切る最小文字数
    max_ngram_length = 12       # ngramで区切る最大文字数
    count_threshold = 200       # 辞書から削除する頻度の閾値
    max_count_diff = 500        # 結合する際の頻度の差の許容値


    # ===================================================================================================================

    print("="*25, "分析開始", "="*25)

    # ===================================================================================================================

    print("ngramで分割し、頻度を測定しています......", end="", flush=True)

    start_time = t.time()

    # ngramで分けて頻度分析をする
    ngrams_by_length = extract_frequent_ngrams_by_length(
        texts,
        min_length=min_ngram_length,
        max_length=max_ngram_length,
        count_threshold=count_threshold,
    )

    print(f" => success!(time: {t.time()-start_time} s)")

    # ===================================================================================================================

    print("単語の重なりを結合しています......", end="", flush=True)

    start_time = t.time()

    # 出現回数の再集計用（N-gram に含まれない改行で結合することで、境界をまたがずに高速カウントする）
    count_texts = ["\n".join(texts)]

    # 単語の重なりを結合(hell, ello -> hello)
    word_counts = merge_ngrams_iteratively(
        ngrams_by_length=ngrams_by_length,
        texts=count_texts,
        min_length=min_ngram_length,
        precomputed_max_length=max_ngram_length,
        count_threshold=count_threshold,
        max_count_diff=max_count_diff,
    )

    print(f" => success!(time: {t.time()-start_time} s)")

    # ===================================================================================================================

    print("余計な文字を削除しています......", end="", flush=True)

    start_time = t.time()

    # 余計な一文字を削除(私は, 私の -> 私)
    word_counts = consolidate_affix_variants(
        word_counts=word_counts,
        texts=count_texts,
        min_stem_length=2,
        min_variants=2,
    )

    print(f" => success!(time: {t.time()-start_time} s)")

    # ===================================================================================================================

    print("2文字のひらがなを削除しています......", end="", flush=True)

    start_time = t.time()

    # 2文字のひらがなを削除
    word_counts = remove_two_char_hiragana_words(word_counts)

    print(f" => success!(time: {t.time()-start_time} s)")

    # ===================================================================================================================

    print("分析が完了しました")

    print("="*50, "辞書", "="*50)

    print(word_counts)

    print("="*50, "検索", "="*50)

    interactive_search(word_counts)


if __name__ == "__main__":
    main()
