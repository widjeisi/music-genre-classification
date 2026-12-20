"""Разбиение треков FMA на выборки по исполнителям."""

import random

import pandas as pd

from common import (
    normalize_genre_name,
    read_features_candidates,
    read_genres,
    read_mel_index,
    save_json,
)
from config import (
    RANDOM_SEED,
    SPLIT_JSON,
    TARGET_GENRE_NAMES,
    TEST_PER_GENRE,
    TRACKS_CSV,
    VALID_PER_GENRE,
)


def get_artist_columns(tracks):
    artist_id_col = None
    artist_name_col = None

    if ("artist", "id") in tracks.columns:
        artist_id_col = ("artist", "id")

    if ("artist", "name") in tracks.columns:
        artist_name_col = ("artist", "name")

    if artist_id_col is None and artist_name_col is None:
        raise ValueError(
            "В tracks.csv не найдены artist/id или artist/name. "
            "Без этого artist-aware split невозможен."
        )

    return artist_id_col, artist_name_col


# ============================================================
# 2. ЧТЕНИЕ ДАННЫХ
# ============================================================

def read_tracks_artist_info():
    tracks = pd.read_csv(
        TRACKS_CSV,
        index_col=0,
        header=[0, 1],
    )

    tracks.index = tracks.index.astype(int)

    artist_id_col, artist_name_col = get_artist_columns(tracks)

    rows = []

    for track_id, row in tracks.iterrows():
        artist_id = None
        artist_name = None

        if artist_id_col is not None:
            value = row[artist_id_col]

            if not pd.isna(value):
                try:
                    artist_id = int(value)
                except Exception:
                    artist_id = str(value)

        if artist_name_col is not None:
            value = row[artist_name_col]

            if not pd.isna(value):
                artist_name = str(value)

        if artist_id is not None:
            artist_key = f"id:{artist_id}"
        elif artist_name is not None:
            artist_key = f"name:{normalize_genre_name(artist_name)}"
        else:
            artist_key = f"unknown_track:{int(track_id)}"

        rows.append({
            "track_id": int(track_id),
            "artist_key": artist_key,
            "artist_id": artist_id,
            "artist_name": artist_name,
        })

    artist_df = pd.DataFrame(rows)
    artist_df["track_id"] = artist_df["track_id"].astype(int)

    return artist_df


def build_master_df():
    genres_df, selected_genre_ids, genre_id_to_label, label_to_genre_id, class_names = read_genres()

    mel_df = read_mel_index(
        genres_df=genres_df,
        selected_genre_ids=selected_genre_ids,
        genre_id_to_label=genre_id_to_label,
    )

    feature_ids = set(read_features_candidates().index)
    artist_df = read_tracks_artist_info()

    df = mel_df.copy()
    df = df[df["track_id"].isin(feature_ids)].copy()

    df = df.merge(
        artist_df,
        on="track_id",
        how="inner",
    )

    df = df.drop_duplicates(subset=["track_id"]).copy()
    df["track_id"] = df["track_id"].astype(int)

    return df, genres_df, selected_genre_ids, label_to_genre_id, class_names


# ============================================================
# 3. ARTIST-AWARE SPLIT
# ============================================================

def select_holdout_for_genre(
    df,
    label,
    target_count,
    forbidden_artists,
    forbidden_track_ids,
    rng,
):
    genre_df = df[df["label"] == label].copy()

    genre_df = genre_df[
        ~genre_df["track_id"].isin(forbidden_track_ids)
    ].copy()

    # Сначала пробуем брать артистов, которых ещё нет в holdout.
    clean_df = genre_df[
        ~genre_df["artist_key"].isin(forbidden_artists)
    ].copy()

    selected_ids = []
    selected_artists = set()

    artist_groups = []

    for artist_key, group in clean_df.groupby("artist_key"):
        ids = group["track_id"].astype(int).tolist()
        artist_groups.append((artist_key, ids))

    # Сначала артисты с меньшим числом треков: так проще набрать ровно 200/100.
    rng.shuffle(artist_groups)
    artist_groups = sorted(artist_groups, key=lambda x: len(x[1]))

    for artist_key, ids in artist_groups:
        if len(selected_ids) >= target_count:
            break

        ids = list(ids)
        rng.shuffle(ids)

        remaining = target_count - len(selected_ids)

        take = ids[:remaining]

        if not take:
            continue

        selected_ids.extend([int(x) for x in take])
        selected_artists.add(str(artist_key))

    # Если не хватило, добираем из любых артистов, но всё равно без уже выбранных track_id.
    if len(selected_ids) < target_count:
        already = set(selected_ids)

        fallback_df = genre_df[
            ~genre_df["track_id"].isin(already)
        ].copy()

        fallback_ids = fallback_df["track_id"].astype(int).tolist()
        rng.shuffle(fallback_ids)

        remaining = target_count - len(selected_ids)
        take = fallback_ids[:remaining]

        selected_ids.extend([int(x) for x in take])

        for track_id in take:
            artist_key = str(
                fallback_df[fallback_df["track_id"] == track_id]["artist_key"].iloc[0]
            )
            selected_artists.add(artist_key)

    if len(selected_ids) != target_count:
        raise ValueError(
            f"Не удалось набрать {target_count} треков для label={label}. "
            f"Набрано: {len(selected_ids)}"
        )

    selected_ids = selected_ids[:target_count]

    selected_artist_keys = set(
        df[df["track_id"].isin(selected_ids)]["artist_key"].astype(str).tolist()
    )

    return selected_ids, selected_artist_keys


def build_artist_aware_split(df, class_names):
    rng = random.Random(RANDOM_SEED)

    print()
    print("=" * 80)
    print("СОЗДАЮ ARTIST-AWARE SPLIT")
    print("=" * 80)

    print("test на жанр :", TEST_PER_GENRE)
    print("valid на жанр:", VALID_PER_GENRE)

    test_ids = []
    valid_ids = []

    test_artists = set()
    valid_artists = set()

    forbidden_track_ids = set()

    # 1. Сначала test.
    for label, genre_name in enumerate(class_names):
        selected_ids, selected_artist_keys = select_holdout_for_genre(
            df=df,
            label=label,
            target_count=TEST_PER_GENRE,
            forbidden_artists=test_artists,
            forbidden_track_ids=forbidden_track_ids,
            rng=rng,
        )

        test_ids.extend(selected_ids)
        test_artists.update(selected_artist_keys)
        forbidden_track_ids.update(selected_ids)

        print()
        print(f"TEST {genre_name}: {len(selected_ids)} треков, artists={len(selected_artist_keys)}")

    # 2. Потом validation, избегая test artists.
    forbidden_for_valid_artists = set(test_artists)

    for label, genre_name in enumerate(class_names):
        selected_ids, selected_artist_keys = select_holdout_for_genre(
            df=df,
            label=label,
            target_count=VALID_PER_GENRE,
            forbidden_artists=forbidden_for_valid_artists | valid_artists,
            forbidden_track_ids=forbidden_track_ids,
            rng=rng,
        )

        valid_ids.extend(selected_ids)
        valid_artists.update(selected_artist_keys)
        forbidden_track_ids.update(selected_ids)

        print()
        print(f"VALID {genre_name}: {len(selected_ids)} треков, artists={len(selected_artist_keys)}")

    test_ids = [int(x) for x in test_ids]
    valid_ids = [int(x) for x in valid_ids]

    holdout_artists = set(test_artists) | set(valid_artists)

    # 3. Train: всё, что не test/valid и не принадлежит test/valid artists.
    train_df = df[
        ~df["track_id"].isin(set(test_ids) | set(valid_ids))
    ].copy()

    train_df = train_df[
        ~train_df["artist_key"].isin(holdout_artists)
    ].copy()

    train_ids = train_df["track_id"].astype(int).tolist()

    train_ids = sorted(set(train_ids))
    valid_ids = sorted(set(valid_ids))
    test_ids = sorted(set(test_ids))

    # Проверки.
    if set(train_ids) & set(valid_ids):
        raise ValueError("train пересекается с valid.")

    if set(train_ids) & set(test_ids):
        raise ValueError("train пересекается с test.")

    if set(valid_ids) & set(test_ids):
        raise ValueError("valid пересекается с test.")

    train_artists = set(
        df[df["track_id"].isin(train_ids)]["artist_key"].astype(str).tolist()
    )

    valid_artists_real = set(
        df[df["track_id"].isin(valid_ids)]["artist_key"].astype(str).tolist()
    )

    test_artists_real = set(
        df[df["track_id"].isin(test_ids)]["artist_key"].astype(str).tolist()
    )

    train_test_artist_overlap = train_artists & test_artists_real
    train_valid_artist_overlap = train_artists & valid_artists_real
    valid_test_artist_overlap = valid_artists_real & test_artists_real

    print()
    print("=" * 80)
    print("SPLIT SUMMARY")
    print("=" * 80)

    print("train:", len(train_ids))
    print("valid:", len(valid_ids))
    print("test :", len(test_ids))

    print()
    print("Artist overlap:")
    print("train/test artists overlap:", len(train_test_artist_overlap))
    print("train/valid artists overlap:", len(train_valid_artist_overlap))
    print("valid/test artists overlap:", len(valid_test_artist_overlap))

    print()
    print("Количество по жанрам:")

    for label, genre_name in enumerate(class_names):
        train_count = int(df[df["track_id"].isin(train_ids) & (df["label"] == label)].shape[0])
        valid_count = int(df[df["track_id"].isin(valid_ids) & (df["label"] == label)].shape[0])
        test_count = int(df[df["track_id"].isin(test_ids) & (df["label"] == label)].shape[0])

        print()
        print(genre_name)
        print("train:", train_count)
        print("valid:", valid_count)
        print("test :", test_count)

        if valid_count != VALID_PER_GENRE:
            raise ValueError(f"{genre_name}: valid должен быть {VALID_PER_GENRE}, получилось {valid_count}")

        if test_count != TEST_PER_GENRE:
            raise ValueError(f"{genre_name}: test должен быть {TEST_PER_GENRE}, получилось {test_count}")

    split = {
        "split_name": "artist_split",
        "artist_aware": True,
        "random_seed": RANDOM_SEED,
        "target_genre_names": TARGET_GENRE_NAMES,
        "test_per_genre": TEST_PER_GENRE,
        "valid_per_genre": VALID_PER_GENRE,
        "train": train_ids,
        "valid": valid_ids,
        "test": test_ids,
        "artist_overlap": {
            "train_test_artist_overlap_count": len(train_test_artist_overlap),
            "train_valid_artist_overlap_count": len(train_valid_artist_overlap),
            "valid_test_artist_overlap_count": len(valid_test_artist_overlap),
            "train_test_artist_overlap_examples": sorted(list(train_test_artist_overlap))[:30],
            "train_valid_artist_overlap_examples": sorted(list(train_valid_artist_overlap))[:30],
            "valid_test_artist_overlap_examples": sorted(list(valid_test_artist_overlap))[:30],
        },
        "counts_by_genre": {},
    }

    for label, genre_name in enumerate(class_names):
        split["counts_by_genre"][genre_name] = {
            "train": int(df[df["track_id"].isin(train_ids) & (df["label"] == label)].shape[0]),
            "valid": int(df[df["track_id"].isin(valid_ids) & (df["label"] == label)].shape[0]),
            "test": int(df[df["track_id"].isin(test_ids) & (df["label"] == label)].shape[0]),
        }

    return split


def main():
    df, genres_df, selected_genre_ids, label_to_genre_id, class_names = build_master_df()

    print()
    print("=" * 80)
    print("MASTER DATAFRAME")
    print("=" * 80)
    print("rows:", len(df))

    print()
    print("Количество доступных треков по жанрам:")

    for label, genre_name in enumerate(class_names):
        count = int((df["label"] == label).sum())
        artists = int(df[df["label"] == label]["artist_key"].nunique())
        print(f"{genre_name}: {count} tracks, {artists} artists")

    split = build_artist_aware_split(df, class_names)

    save_json(split, SPLIT_JSON)

    print()
    print("=" * 80)
    print("ГОТОВО")
    print("=" * 80)
    print("Split сохранён:")
    print(SPLIT_JSON)


if __name__ == "__main__":
    main()
