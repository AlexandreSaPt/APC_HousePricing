import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / ".." / ".." / "data"
RULES_PATH = BASE / "feature_rules.json"
INPUT_CSV = DATA / "raw_idealista.csv"
OUTPUT_CSV = DATA / "idealista_w_all_features.csv"


def remove_matched(df_specific, matched):
    keys = pd.MultiIndex.from_frame(df_specific[["id", "specific_features_raw"]])
    mkeys = pd.MultiIndex.from_frame(
        matched[["id", "specific_features_raw"]].drop_duplicates()
    )
    return df_specific.loc[~keys.isin(mkeys)].copy()


def match_rows(df_specific, pattern, mode):
    s = df_specific["specific_features_raw"]
    if mode == "exact":
        return df_specific[s.eq(pattern)]
    if mode == "regex_contains":
        return df_specific[s.str.contains(pattern, na=False, regex=True)]
    if mode == "fullmatch":
        return df_specific[s.str.fullmatch(pattern, na=False)]
    # contains (literal)
    return df_specific[s.str.contains(pattern, na=False, regex=False)]


def flag_values(ids, matched_ids):
    """Return 1.0 where the feature is found, NaN where it is not found."""
    found = ids.isin(matched_ids)
    return found.astype(float).where(found, float("nan"))


def main():
    df = pd.read_csv(INPUT_CSV)
    df.drop(columns=["advertiser_comment"], inplace=True)
    df.drop_duplicates(subset=["id"], inplace=True)

    df_specific = df.loc[:, ["id", "specific_features_raw"]].copy()
    df_specific["specific_features_raw"] = df_specific["specific_features_raw"].str.split("|")
    df_specific = df_specific.explode("specific_features_raw").reset_index(drop=True)
    df_feat = df.loc[:, ["id"]].copy()

    config = json.loads(RULES_PATH.read_text(encoding="utf-8"))

    # Simple boolean / numeric rules from JSON, in order.
    for rule in config["rules"]:
        col = rule["column"]
        mode = rule.get("mode", "contains")
        pattern = rule["pattern"]
        matched = match_rows(df_specific, pattern, mode).copy()
        df_feat[col] = flag_values(df_feat["id"], matched["id"])
        df_specific = remove_matched(df_specific, matched)

    for rule in config["numeric"]:
        col = rule["column"]
        mode = rule.get("mode", "fullmatch")
        pattern = rule["pattern"]
        extract = rule["extract"]
        matched = match_rows(df_specific, pattern, mode).copy()
        extracted = matched["specific_features_raw"].str.extract(extract, expand=False)
        matched[col] = pd.to_numeric(extracted, errors="coerce").astype(float)
        df_feat[col] = df_feat["id"].map(matched.set_index("id")[col])
        df_specific = remove_matched(df_specific, matched)

    # Extra removals without new columns.
    for pattern in config["removals"]:
        matched = match_rows(df_specific, pattern, "contains")
        df_specific = remove_matched(df_specific, matched)

    # --- Complex extractions (kept as small dedicated blocks) ---

    # Area (European number formatting).
    df_area = df_specific[
        df_specific["specific_features_raw"].str.contains("área bruta", na=False)
    ].copy()
    tmp = df_area
    tmp["area_bruta_m2"] = (
        pd.to_numeric(
            tmp["specific_features_raw"]
            .str.extract(r"([\d,.]+)\s*m²\s*área bruta", expand=False)
            .str.replace(".", "", regex=False)
            .str.replace(",", ".", regex=False),
            errors="coerce",
        )
        .round()
        .astype("Int64")
    )
    tmp["area_util_m2"] = (
        pd.to_numeric(
            tmp["specific_features_raw"]
            .str.extract(r"([\d,.]+)\s*m²\s*úteis", expand=False)
            .str.replace(".", "", regex=False)
            .str.replace(",", ".", regex=False),
            errors="coerce",
        )
        .round()
        .astype("Int64")
    )
    df_feat["area_bruta_m2"] = df_feat["id"].map(tmp.set_index("id")["area_bruta_m2"])
    df_feat["area_util_m2"] = df_feat["id"].map(tmp.set_index("id")["area_util_m2"])
    # ensure nullable int dtype
    df_feat["area_bruta_m2"] = df_feat["area_bruta_m2"].astype("Int64")
    df_feat["area_util_m2"] = df_feat["area_util_m2"].astype("Int64")
    df_specific = remove_matched(df_specific, df_area)

    # Bathrooms (plural/singular + "Sem casa de banho").
    df_bathrooms_plural = df_specific[
        df_specific["specific_features_raw"].str.contains("casas de banho", na=False)
    ].copy()
    df_bathrooms_singular = df_specific[
        df_specific["specific_features_raw"].str.contains("casa de banho", na=False)
    ].copy()
    df_bathrooms_plural["bathrooms"] = (
        df_bathrooms_plural["specific_features_raw"]
        .str.extract(r"(\d+)\s*casas de banho", expand=False)
        .astype(float)
    )
    df_bathrooms_singular["bathrooms"] = (
        df_bathrooms_singular["specific_features_raw"]
        .str.extract(r"(\d+)\s*casa de banho", expand=False)
        .astype(float)
    )
    df_bathrooms_singular.loc[
        df_bathrooms_singular["specific_features_raw"].str.contains(
            "Sem casa de banho", na=False
        ),
        "bathrooms",
    ] = 0
    matched_bathrooms = pd.concat(
        [df_bathrooms_plural, df_bathrooms_singular], ignore_index=True
    )
    bathrooms_by_id = matched_bathrooms.set_index("id")["bathrooms"]
    df_feat["bathrooms"] = df_feat["id"].map(bathrooms_by_id)
    df_specific = remove_matched(df_specific, matched_bathrooms)

    # Lote size.
    df_lote = df_specific[
        df_specific["specific_features_raw"].str.contains(
            r"Lote de [\d.,]+\s*m²", na=False, regex=True
        )
    ].copy()
    df_lote["lote_size_m2"] = (
        df_lote["specific_features_raw"]
        .str.extract(r"Lote de ([\d.,]+)\s*m²", expand=False)
        .str.replace(r"[.,]", "", regex=True)
        .astype("Int64")
    )
    df_feat["lote_size_m2"] = df_feat["id"].map(
        df_lote.set_index("id")["lote_size_m2"]
    )
    df_feat["lote_size_m2"] = df_feat["lote_size_m2"].astype("Int64")
    df_specific = remove_matched(df_specific, df_lote)

    # Orientation (4 flags).
    df_orientacao = df_specific[
        df_specific["specific_features_raw"].str.contains("Orientação", na=False)
    ].copy()
    on = df_orientacao[df_orientacao["specific_features_raw"].str.contains("Norte", na=False)]
    os_ = df_orientacao[df_orientacao["specific_features_raw"].str.contains("Sul", na=False)]
    oe = df_orientacao[df_orientacao["specific_features_raw"].str.contains("Este", na=False)]
    oo = df_orientacao[df_orientacao["specific_features_raw"].str.contains("Oeste", na=False)]
    df_feat["orientacao_norte"] = flag_values(df_feat["id"], on["id"])
    df_feat["orientacao_sul"] = flag_values(df_feat["id"], os_["id"])
    df_feat["orientacao_este"] = flag_values(df_feat["id"], oe["id"])
    df_feat["orientacao_oeste"] = flag_values(df_feat["id"], oo["id"])
    df_specific = remove_matched(df_specific, df_orientacao)

    # type_of_moradia enum.
    df_moradia_em_banda = df_specific[
        df_specific["specific_features_raw"].str.contains("Moradia em banda", na=False)
    ]
    df_moradia_independente = df_specific[
        df_specific["specific_features_raw"].str.contains("Moradia independente", na=False)
    ]
    df_moradia_geminada = df_specific[
        df_specific["specific_features_raw"].str.contains("Moradia geminada", na=False)
    ]
    df_andar_de_moradia = df_specific[
        df_specific["specific_features_raw"].str.contains("Andar de moradia", na=False)
    ]
    if (
        df_moradia_em_banda["id"].isin(df_moradia_independente["id"]).any()
        or df_moradia_em_banda["id"].isin(df_moradia_geminada["id"]).any()
        or df_moradia_em_banda["id"].isin(df_andar_de_moradia["id"]).any()
        or df_moradia_independente["id"].isin(df_moradia_geminada["id"]).any()
        or df_moradia_independente["id"].isin(df_andar_de_moradia["id"]).any()
        or df_moradia_geminada["id"].isin(df_andar_de_moradia["id"]).any()
    ):
        raise ValueError("The moradia types are not mutually exclusive.")
    moradia_type = (
        df_feat["id"].isin(df_moradia_em_banda["id"]).astype(int) * 1
        + df_feat["id"].isin(df_moradia_independente["id"]).astype(int) * 2
        + df_feat["id"].isin(df_moradia_geminada["id"]).astype(int) * 3
        + df_feat["id"].isin(df_andar_de_moradia["id"]).astype(int) * 4
    )
    df_feat["type_of_moradia"] = moradia_type.astype(float).where(
        moradia_type != 0, float("nan")
    )
    df_specific = remove_matched(
        df_specific,
        pd.concat(
            [
                df_moradia_em_banda,
                df_moradia_independente,
                df_moradia_geminada,
                df_andar_de_moradia,
            ],
            ignore_index=True,
        ),
    )

    # floor_number.
    floor_pattern = r"(\d+)\s*\.?\s*º\s*andar"
    floor_contains = r"\d+\s*\.?\s*º\s*andar"
    ground_floor_pattern = r"Rés do chão"
    negative_floor_pattern = r"Andar\s*(-\d+)"
    negative_contains = r"Andar\s*-\d+"
    df_floor_number = df_specific[
        df_specific["specific_features_raw"].str.contains(floor_contains, na=False, regex=True)
        | df_specific["specific_features_raw"].str.contains(ground_floor_pattern, na=False, regex=True)
        | df_specific["specific_features_raw"].str.contains(negative_contains, na=False, regex=True)
    ].copy()
    positive_floor = pd.to_numeric(
        df_floor_number["specific_features_raw"].str.extract(floor_pattern, expand=False),
        errors="coerce",
    )
    negative_floor = pd.to_numeric(
        df_floor_number["specific_features_raw"].str.extract(negative_floor_pattern, expand=False),
        errors="coerce",
    )
    # Numbered floors keep their value, basements keep the negative number,
    # and "Rés do chão" is 0. Rows without a floor match stay NaN via the id map.
    df_floor_number["floor_number"] = (
        positive_floor.fillna(negative_floor).fillna(0).astype(int)
    )
    df_feat["floor_number"] = df_feat["id"].map(
        df_floor_number.set_index("id")["floor_number"]
    )
    # keep float for NaN; original map of int -> float column
    df_feat["floor_number"] = df_feat["floor_number"].astype(float)
    df_specific = remove_matched(df_specific, df_floor_number)

    # number_of_floors.
    number_of_floors_pattern = r"(\d+)\s+andar(?:es)?\b"
    number_of_floors_contains = r"\d+\s+andar(?:es)?\b"
    df_number_of_floors = df_specific[
        df_specific["specific_features_raw"].str.contains(
            number_of_floors_contains, na=False, regex=True
        )
    ].copy()
    df_number_of_floors["number_of_floors"] = (
        pd.to_numeric(
            df_number_of_floors["specific_features_raw"].str.extract(
                number_of_floors_pattern, expand=False
            ),
            errors="coerce",
        )
        .fillna(0)
        .astype(int)
    )
    df_feat["number_of_floors"] = df_feat["id"].map(
        df_number_of_floors.set_index("id")["number_of_floors"]
    )
    df_feat["number_of_floors"] = df_feat["number_of_floors"].astype(float)
    df_specific = remove_matched(df_specific, df_number_of_floors)

    # --- Merge and export ---
    df_feat_full = df.merge(df_feat, on="id", how="left").drop(
        columns=["specific_features_raw"]
    )

    df_feat_full = df_feat_full[config["column_order"]]

    df_feat_full.to_csv(OUTPUT_CSV, index=False)
    print("written", OUTPUT_CSV)


if __name__ == "__main__":
    main()
