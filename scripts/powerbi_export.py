"""
Export de la couche Power BI (modèle en étoile) à partir du gold et des résultats d'analyse.

Lit :
    - gold/       : entities, indicators, indicators_values, trade_data, trade_flow
    - Analysis_files/Trade, /Indicators, /Link : résultats des notebooks

Produit 11 tables (les tables déconnectées Focus_Country et Comparison_Country
sont créées en DAX dans Power BI, voir le bas du fichier) :

    Dimensions : dim_country, dim_partner, dim_indicator, dim_year, dim_flow,
                 bridge_indicator_pillar
    Faits      : fact_trade, fact_macro, fact_risk_annual,
                 fact_bilateral_dependency, fact_macro_dynamics
    Grain pays : country_scores

Cibles : csv (par défaut) ou base de données via les connecteurs de src/db.

Usage autonome :
    python powerbi_export.py --gold-dir data/gold --analysis-dir data/Analysis_files \
                             --target csv --out-dir data/powerbi
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Callable

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paramètres du modèle
# ---------------------------------------------------------------------------
MIN_YEAR = 2015
MAX_YEAR = 2024                 # 2025 partielle dans Comtrade -> exclue
WORLD_KEY = 296                 # partenaire agrégé "World" dans entities
FLOW_KEYS = {1: "Import", 2: "Export"}
FRANCE_KEY = 96
GROUPE_DEFAUT_ISO3 = ["DEU", "ITA", "ESP", "GBR"]
COVERAGE_THRESHOLD = 0.90       # année "complète" si n déclarants >= 90 % de la médiane
DB_SCHEMA = "powerbi"

# Poids des piliers (notebook Indicators) — utilisés pour la table pont et le sens de lecture
PILLAR_WEIGHTS = {
    "Economic Health": {
        "GDP per capita (current US$)": 0.25,
        "Unemployment, total (% of total labor force) (modeled ILO estimate)": -0.20,
        "Inflation, consumer prices (annual %)": -0.20,
        "Current account balance (% of GDP)": 0.15,
        "Real interest rate (%)": -0.10,
        "Expense (% of GDP)": -0.10,
    },
    "Performance": {
        "GDP per capita (current US$)": 0.30,
        "Unemployment, total (% of total labor force) (modeled ILO estimate)": -0.20,
        "Inflation, consumer prices (annual %)": -0.15,
        "Current account balance (% of GDP)": 0.15,
        "Trade (% of GDP)": 0.10,
        "Real interest rate (%)": -0.10,
    },
    "Competitiveness": {
        "Trade (% of GDP)": 0.30,
        "Current account balance (% of GDP)": 0.25,
        "GDP per capita (current US$)": 0.20,
        "Inflation, consumer prices (annual %)": -0.15,
        "Unemployment, total (% of total labor force) (modeled ILO estimate)": -0.10,
    },
}

# Colonnes catégorielles (profils) placées dans dim_country, par fichier source
PROFILE_COLS = {
    "df_structural": [
        "size_profile", "balance_profile", "growth_profile", "stability_profile",
        "consistency_profile", "structural_profile", "static_quadrant",
        "dynamic_quadrant", "strategic_quadrant", "trade_profile", "meta_profile",
    ],
    "df_combined": ["combined_profile", "strategic_quadrant_combined"],
    "df_full_periode": [
        "profile_full_periode", "dominant_profile", "stability_label",
        "profile_recent", "drift", "divergence_category",
    ],
}

COMBINED_ONLY_NUMERIC = ["combined_score", "f_norm_rank", "g_norm_rank"]

# Pays de référence par défaut (ISO3 focus -> ISO3 référence) ; les autres pays
# prennent le pays classé juste devant au combined_score (le 1er prend le 2e),
# et FALLBACK_BENCHMARK_ISO3 s'ils n'ont pas de score.
BENCHMARK_DEFAULTS = {
    "FRA": "DEU", "DEU": "FRA", "ITA": "ESP", "ESP": "ITA", "GBR": "FRA",
    "TUN": "MAR", "MAR": "TUN", "DZA": "MAR", "CAN": "AUS", "LUX": "BEL",
    "SEN": "CIV", "ARE": "SAU", "QAT": "ARE", "SAU": "ARE",
    "USA": "CHN", "CHN": "USA", "JPN": "KOR", "KOR": "JPN", "IND": "CHN",
}
FALLBACK_BENCHMARK_ISO3 = "DEU"


# ---------------------------------------------------------------------------
# Lecture
# ---------------------------------------------------------------------------
class Sources:
    """Charge à la demande les fichiers gold et analyse."""

    def __init__(self, gold_dir: Path, analysis_dir: Path):
        self.gold_dir = Path(gold_dir)
        self.analysis_dir = Path(analysis_dir)
        self._cache: dict[str, pd.DataFrame] = {}

    def gold(self, name: str) -> pd.DataFrame:
        return self._read(f"gold:{name}", self.gold_dir / name / f"{name}.csv")

    def analysis(self, sub: str, name: str, **kw) -> pd.DataFrame:
        return self._read(f"{sub}:{name}", self.analysis_dir / sub / f"{name}.csv", **kw)

    def _read(self, key: str, path: Path, **kw) -> pd.DataFrame:
        if key not in self._cache:
            logger.info("Lecture %s", path)
            self._cache[key] = pd.read_csv(path, low_memory=False, **kw)
        return self._cache[key]


def _name_to_key(src: Sources) -> dict[str, int]:
    """country_name (nom Comtrade, utilisé par les notebooks) -> entity_key."""
    ent = src.gold("entities").dropna(subset=["country_name"])
    if not ent["country_name"].is_unique:
        raise ValueError("entities.country_name n'est pas unique : mapping impossible")
    return dict(zip(ent["country_name"], ent["entity_key"]))


def _add_key(df: pd.DataFrame, mapping: dict[str, int], name_col: str,
             key_col: str, label: str) -> pd.DataFrame:
    """Remplace une colonne de noms par la clé entity_key ; échoue si un nom est inconnu."""
    keys = df[name_col].map(mapping)
    unknown = df.loc[keys.isna() & df[name_col].notna(), name_col].unique()
    if len(unknown):
        raise ValueError(f"{label} : noms sans entity_key -> {sorted(unknown)[:10]}")
    out = df.copy()
    out.insert(0, key_col, keys.astype("Int64"))
    return out.drop(columns=[name_col])


def _year_filter(df: pd.DataFrame, col: str = "year") -> pd.DataFrame:
    return df[df[col].between(MIN_YEAR, MAX_YEAR)]


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------
def build_dim_country(src: Sources) -> pd.DataFrame:
    ent = src.gold("entities")
    dim = pd.DataFrame({
        "entity_key": ent["entity_key"],
        "country": ent["country_name"].fillna(ent["wb_country_name"]),
        "country_name": ent["country_name"],
        "wb_country_name": ent["wb_country_name"],
        "iso3": ent["wb_country_iso3"].fillna(ent["country_iso3"]),
        "comtrade_code": ent["country_code"].astype("Int64"),
        "wb_code": ent["wb_country_code"].astype("Int64"),
        "entity_type": ent["entity_type"],
        "is_aggregate": ent["entity_type"].eq("ENTITY"),
    })
    dim["default_group"] = dim["iso3"].isin(GROUPE_DEFAUT_ISO3) & ~dim["is_aggregate"]

    mapping = _name_to_key(src)
    for fname, cols in PROFILE_COLS.items():
        df = src.analysis("Trade", fname)[["country_name", *cols]]
        df = _add_key(df, mapping, "country_name", "entity_key", fname)
        dim = dim.merge(df, on="entity_key", how="left")
    return dim


def build_dim_partner(dim_country: pd.DataFrame) -> pd.DataFrame:
    cols = ["entity_key", "country", "iso3", "entity_type", "is_aggregate"]
    dim = dim_country.loc[dim_country["entity_key"] != WORLD_KEY, cols].copy()
    return dim.rename(columns={"entity_key": "partner_key", "country": "partner"})


def build_dim_indicator(src: Sources) -> pd.DataFrame:
    ind = src.gold("indicators")
    kw = (src.analysis("Link", "df_kw")[["indicator", "ind_label", "ind_flag"]]
          .drop_duplicates("indicator")
          .rename(columns={"indicator": "indicator_name",
                           "ind_label": "short_label", "ind_flag": "flag"}))
    dim = ind.merge(kw, on="indicator_name", how="left")

    signs: dict[str, int] = {}
    for weights in PILLAR_WEIGHTS.values():
        for name, w in weights.items():
            s = 1 if w > 0 else -1
            if signs.setdefault(name, s) != s:
                raise ValueError(f"Signe incohérent entre piliers pour {name}")
    dim["direction"] = dim["indicator_name"].map(signs).astype("Int64")   # +1 / -1 / vide
    dim["in_pillars"] = dim["direction"].notna()
    return dim


def build_bridge_indicator_pillar(dim_ind: pd.DataFrame) -> pd.DataFrame:
    name_to_key = dict(zip(dim_ind["indicator_name"], dim_ind["indicator_key"]))
    rows = []
    for pilier, weights in PILLAR_WEIGHTS.items():
        for name, w in weights.items():
            if name not in name_to_key:
                raise ValueError(f"Indicateur de pilier absent du gold : {name}")
            rows.append({"pillar": pilier, "indicator_key": name_to_key[name],
                         "weight": w, "weight_abs": abs(w)})
    return pd.DataFrame(rows)


def build_dim_flow(src: Sources) -> pd.DataFrame:
    flux = src.gold("trade_flow")
    flux = flux[flux["flow_key"].isin(FLOW_KEYS)].copy()
    flux["flow"] = flux["flow_key"].map(FLOW_KEYS)
    return flux[["flow_key", "flow_code", "flow"]]


def build_dim_year(fact_trade: pd.DataFrame) -> pd.DataFrame:
    n = fact_trade.groupby("year")["reporter_key"].nunique()
    seuil = COVERAGE_THRESHOLD * n.median()
    dim = pd.DataFrame({"year": range(MIN_YEAR, MAX_YEAR + 1)})
    dim["n_reporters"] = dim["year"].map(n).astype("Int64")
    dim["full_coverage"] = dim["n_reporters"].fillna(0) >= seuil
    return dim


# ---------------------------------------------------------------------------
# Faits
# ---------------------------------------------------------------------------
def build_fact_trade(src: Sources) -> pd.DataFrame:
    td = src.gold("trade_data")
    td = _year_filter(td)
    td = td[(td["partner_key"] != WORLD_KEY) & td["flow_key"].isin(FLOW_KEYS)]
    return (td[["reporter_key", "partner_key", "flow_key", "year", "primaryValue"]]
            .rename(columns={"primaryValue": "value_usd"})
            .reset_index(drop=True))


def build_fact_macro(src: Sources) -> pd.DataFrame:
    iv = _year_filter(src.gold("indicators_values"))
    iv = iv.dropna(subset=["value"])          # une valeur absente = pas de ligne (BLANK en DAX)
    return iv[["entity_key", "indicator_key", "year", "value"]].reset_index(drop=True)


def build_fact_risk_annual(src: Sources) -> pd.DataFrame:
    mapping = _name_to_key(src)
    df = _year_filter(src.analysis("Trade", "df_final"))
    df = _add_key(df, mapping, "country_name", "entity_key", "df_final")
    df = _add_key(df, mapping, "top_partner", "top_partner_key", "df_final.top_partner")
    return df.reset_index(drop=True)


def build_fact_bilateral_dependency(src: Sources) -> pd.DataFrame:
    mapping = _name_to_key(src)
    df = _year_filter(src.analysis("Trade", "df_bdi"))
    df = df.assign(is_dominant_partner=df["dominant_partner"].eq(df["partner_name"]))
    df = df.drop(columns=["dominant_partner", "dependency_type"])   # texte dérivable
    df = _add_key(df, mapping, "partner_name", "partner_key", "df_bdi.partner")
    df = _add_key(df, mapping, "country_name", "entity_key", "df_bdi.country")
    return df.reset_index(drop=True)


def build_fact_macro_dynamics(src: Sources, dim_ind: pd.DataFrame) -> pd.DataFrame:
    g = src.analysis("Indicators", "growth_df")
    code_to_key = dict(zip(dim_ind["indicator_code"], dim_ind["indicator_key"]))
    g = g.assign(indicator_key=g["indicator_code"].map(code_to_key))
    if g["indicator_key"].isna().any():
        raise ValueError("growth_df : indicator_code inconnu")
    drop = ["entity_type", "country_name", "indicator_code", "indicator_name"]
    cols = ["entity_key", "indicator_key"] + [c for c in g.columns
                                              if c not in drop + ["entity_key", "indicator_key"]]
    return g[cols].reset_index(drop=True)


def build_country_scores(src: Sources) -> pd.DataFrame:
    """Une ligne par pays : scores numériques commerce, bilatéral et macro."""
    mapping = _name_to_key(src)
    profile_cols = {c for cols in PROFILE_COLS.values() for c in cols}

    structural = src.analysis("Trade", "df_structural")
    structural = structural.drop(columns=[c for c in structural if c in profile_cols])

    combined = src.analysis("Trade", "df_combined")[["country_name", *COMBINED_ONLY_NUMERIC]]

    full = src.analysis("Trade", "df_full_periode")
    full = full.drop(columns=[c for c in full if c in profile_cols])
    full = full.rename(columns={c: f"{c}_bilat" for c in full
                                if c != "country_name" and c in structural})

    multi = src.analysis("Indicators", "multi_df")
    multi.columns = [c.replace("Economic Health", "health").replace(" ", "_").lower()
                     if c != "country_name" else c for c in multi.columns]

    parts = [("df_structural", structural), ("df_combined", combined),
             ("df_full_periode", full), ("multi_df", multi)]
    out = None
    for label, df in parts:
        df = _add_key(df, mapping, "country_name", "entity_key", label)
        if "top_partner" in df:
            df = _add_key(df, mapping, "top_partner", "top_partner_key", f"{label}.top_partner")
        out = df if out is None else out.merge(df, on="entity_key", how="outer")

    out["has_trade_scores"] = out["entity_key"].isin(
        _add_key(structural[["country_name"]], mapping, "country_name", "entity_key", "s")["entity_key"])
    out["has_macro_scores"] = out["health_value"].notna()
    return out


# ---------------------------------------------------------------------------
# Contrôles
# ---------------------------------------------------------------------------
STRUCTURAL_DIMENSIONS = [
    ("z_export_share", "Export share"), ("z_import_share", "Import share"),
    ("z_coverage_ratio", "Coverage ratio"), ("z_cagr_export", "Export growth"),
    ("z_cagr_import", "Import growth"), ("z_volatility_export", "Export volatility"),
    ("z_volatility_import", "Import volatility"), ("z_negfreq_export", "Export decline freq."),
    ("z_negfreq_import", "Import decline freq."),
]
RADAR_Z_MIN, RADAR_Z_MAX = -1.5, 3.0



def add_default_benchmark(dim_country: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Ajoute default_benchmark_key : table BENCHMARK_DEFAULTS, sinon pays classé juste devant."""
    countries = dim_country[~dim_country["is_aggregate"]]
    iso_to_key = dict(zip(countries["iso3"], countries["entity_key"]))
    ranked = (scores.dropna(subset=["combined_score"])
              .sort_values("combined_score", ascending=False)["entity_key"].tolist())
    fallback = iso_to_key[FALLBACK_BENCHMARK_ISO3]

    def pick(row):
        if row["is_aggregate"]:
            return pd.NA
        target = BENCHMARK_DEFAULTS.get(row["iso3"])
        if target is not None:
            if target not in iso_to_key:
                raise ValueError(f"Pays de référence inconnu : {target}")
            return iso_to_key[target]
        k = row["entity_key"]
        if k in ranked:
            i = ranked.index(k)
            return ranked[1] if i == 0 else ranked[i - 1]
        return fallback

    out = dim_country.copy()
    out["default_benchmark_key"] = out.apply(pick, axis=1).astype("Int64")
    return out


GROUP_DEFAULTS = {          # groupes de comparaison choisis à la main (sinon : 4 voisins au classement)
    "FRA": ["DEU", "ITA", "ESP", "GBR"], "DEU": ["FRA", "ITA", "NLD", "GBR"],
    "ITA": ["FRA", "DEU", "ESP", "PRT"], "ESP": ["FRA", "DEU", "ITA", "PRT"],
    "GBR": ["FRA", "DEU", "ITA", "NLD"], "BEL": ["NLD", "DEU", "FRA", "LUX"],
    "NLD": ["BEL", "DEU", "FRA", "LUX"], "LUX": ["BEL", "NLD", "CHE", "IRL"],
    "USA": ["CHN", "DEU", "JPN", "GBR"], "CAN": ["AUS", "MEX", "GBR", "JPN"],
    "CHN": ["USA", "JPN", "KOR", "DEU"], "JPN": ["CHN", "KOR", "USA", "DEU"],
    "BRA": ["ARG", "MEX", "CHL", "COL"], "AUS": ["CAN", "NZL", "KOR", "CHL"],
    "TUN": ["MAR", "DZA", "EGY", "JOR"], "SAU": ["ARE", "KWT", "OMN", "QAT"],
    "QAT": ["ARE", "KWT", "OMN", "SAU"],
}
GROUP_SIZE = 4


def load_country_classes(class_file: Path | None) -> pd.DataFrame | None:
    """Région et groupe de revenu Banque mondiale (fichier CLASS.xlsx), indexés par code ISO3."""
    if class_file is None:
        return None
    df = pd.read_excel(class_file, sheet_name="List of economies")
    df = df.rename(columns={"Code": "iso3", "Region": "region", "Income group": "income_group"})
    return df.dropna(subset=["region"])[["iso3", "region", "income_group"]]


def build_comparison_group(dim_country: pd.DataFrame, scores: pd.DataFrame,
                           classes: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Groupe de comparaison par défaut de chaque pays (GROUP_SIZE membres) :
      1. choix manuel (GROUP_DEFAULTS) ;
      2. sinon les pays de la même région Banque mondiale les plus proches au score combiné ;
      3. complété si besoin par le même groupe de revenu, puis par les voisins au classement mondial ;
      4. pays sans score : les pays de sa région les mieux classés, sinon le groupe européen.
    """
    countries = dim_country[~dim_country["is_aggregate"]]
    iso_to_key = dict(zip(countries["iso3"], countries["entity_key"]))
    key_to_iso = {v: k for k, v in iso_to_key.items()}
    sc = scores.dropna(subset=["combined_score"]).set_index("entity_key")["combined_score"]
    ranked = sc.sort_values(ascending=False).index.tolist()
    region = dict(zip(classes["iso3"], classes["region"])) if classes is not None else {}
    income = dict(zip(classes["iso3"], classes["income_group"])) if classes is not None else {}
    fallback = [iso_to_key[i] for i in GROUPE_DEFAUT_ISO3]

    def nearest(k, pool):
        """Membres du pool triés par écart de score avec k (ou par score décroissant si k n'a pas de score)."""
        pool = [m for m in pool if m != k and m in sc.index]
        if k in sc.index:
            return sorted(pool, key=lambda m: abs(sc[m] - sc[k]))
        return sorted(pool, key=lambda m: -sc[m])

    rows = []
    for _, r in countries.iterrows():
        k, iso = r["entity_key"], r["iso3"]
        if iso in GROUP_DEFAULTS:
            members, src = [], "manual"
            for g in GROUP_DEFAULTS[iso]:
                if g not in iso_to_key:
                    raise ValueError(f"Groupe de {iso} : pays inconnu {g}")
                members.append(iso_to_key[g])
        else:
            members, src = [], None
            reg, inc = region.get(iso), income.get(iso)
            if reg is not None:
                members = nearest(k, [m for m in ranked if region.get(key_to_iso.get(m)) == reg])[:GROUP_SIZE]
                src = "region"
            if len(members) < GROUP_SIZE and inc is not None:
                extra = nearest(k, [m for m in ranked if income.get(key_to_iso.get(m)) == inc and m not in members])
                members += extra[:GROUP_SIZE - len(members)]
                src = src or "income"
            if len(members) < GROUP_SIZE and k in sc.index:
                extra = nearest(k, [m for m in ranked if m not in members])
                members += extra[:GROUP_SIZE - len(members)]
                src = src or "rank"
            if not members:
                members, src = [m for m in fallback if m != k][:GROUP_SIZE], "fallback"
        for order, m in enumerate(members, 1):
            rows.append({"focus_key": k, "member_key": m, "member_order": order, "source": src})
    return pd.DataFrame(rows)


def validate(tables: dict[str, pd.DataFrame]) -> None:
    pk = {"dim_country": ["entity_key"], "dim_partner": ["partner_key"],
          "dim_indicator": ["indicator_key"], "dim_year": ["year"],
          "dim_flow": ["flow_key"], "country_scores": ["entity_key"],
          "bridge_indicator_pillar": ["pillar", "indicator_key"],
          "fact_trade": ["reporter_key", "partner_key", "flow_key", "year"],
          "fact_macro": ["entity_key", "indicator_key", "year"],
          "fact_risk_annual": ["entity_key", "year"],
          "fact_bilateral_dependency": ["entity_key", "partner_key", "year"],
          "fact_macro_dynamics": ["entity_key", "indicator_key"],
          "comparison_group": ["focus_key", "member_key"]}
    for t, cols in pk.items():
        n = tables[t].duplicated(cols).sum()
        if n:
            raise ValueError(f"{t} : {n} doublons sur la clé {cols}")

    fk = [("fact_trade", "reporter_key", "dim_country", "entity_key"),
          ("fact_trade", "partner_key", "dim_partner", "partner_key"),
          ("fact_trade", "flow_key", "dim_flow", "flow_key"),
          ("fact_trade", "year", "dim_year", "year"),
          ("fact_macro", "entity_key", "dim_country", "entity_key"),
          ("fact_macro", "indicator_key", "dim_indicator", "indicator_key"),
          ("fact_macro", "year", "dim_year", "year"),
          ("fact_risk_annual", "entity_key", "dim_country", "entity_key"),
          ("fact_risk_annual", "year", "dim_year", "year"),
          ("fact_bilateral_dependency", "entity_key", "dim_country", "entity_key"),
          ("fact_bilateral_dependency", "partner_key", "dim_partner", "partner_key"),
          ("fact_bilateral_dependency", "year", "dim_year", "year"),
          ("fact_macro_dynamics", "entity_key", "dim_country", "entity_key"),
          ("fact_macro_dynamics", "indicator_key", "dim_indicator", "indicator_key"),
          ("bridge_indicator_pillar", "indicator_key", "dim_indicator", "indicator_key"),
          ("country_scores", "entity_key", "dim_country", "entity_key"),
          ("comparison_group", "focus_key", "dim_country", "entity_key"),
          ("comparison_group", "member_key", "dim_country", "entity_key")]
    dc = tables["dim_country"]
    bad = ~dc["default_benchmark_key"].dropna().isin(dc["entity_key"])
    if bad.any():
        raise ValueError(f"default_benchmark_key : {bad.sum()} clés inconnues")
    for fact, col, dim, dcol in fk:
        orphans = ~tables[fact][col].isin(tables[dim][dcol])
        if orphans.any():
            raise ValueError(f"{fact}.{col} : {orphans.sum()} valeurs absentes de {dim}.{dcol}")

    for t in ["fact_trade", "fact_macro", "fact_risk_annual", "country_scores"]:
        col = "reporter_key" if t == "fact_trade" else "entity_key"
        if not tables[t][col].eq(FRANCE_KEY).any():
            raise ValueError(f"France (entity_key {FRANCE_KEY}) absente de {t}")
    logger.info("Contrôles OK : clés uniques, aucune clé orpheline, France présente")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build_all(gold_dir: Path, analysis_dir: Path, class_file: Path | None = None) -> dict[str, pd.DataFrame]:
    src = Sources(gold_dir, analysis_dir)
    dim_country = build_dim_country(src)
    dim_ind = build_dim_indicator(src)
    fact_trade = build_fact_trade(src)
    tables = {
        "dim_country": dim_country,
        "dim_partner": build_dim_partner(dim_country),
        "dim_indicator": dim_ind,
        "bridge_indicator_pillar": build_bridge_indicator_pillar(dim_ind),
        "dim_flow": build_dim_flow(src),
        "dim_year": build_dim_year(fact_trade),
        "fact_trade": fact_trade,
        "fact_macro": build_fact_macro(src),
        "fact_risk_annual": build_fact_risk_annual(src),
        "fact_bilateral_dependency": build_fact_bilateral_dependency(src),
        "fact_macro_dynamics": build_fact_macro_dynamics(src, dim_ind),
        "country_scores": build_country_scores(src),
    }
    tables["dim_country"] = add_default_benchmark(tables["dim_country"], tables["country_scores"])
    tables["comparison_group"] = build_comparison_group(tables["dim_country"], tables["country_scores"],
                                                         load_country_classes(class_file))
    validate(tables)
    return tables


def csv_writer(out_dir: Path) -> Callable[[pd.DataFrame, str], None]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def write(df: pd.DataFrame, name: str) -> None:
        df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8")
    return write


def db_writer(connector, schema: str = DB_SCHEMA) -> Callable[[pd.DataFrame, str], None]:
    """
    À BRANCHER sur l'interface réelle de src/db (seul point dépendant des connecteurs).
    Attendu : remplacer entièrement la table schema.name par df.
    """
    def write(df: pd.DataFrame, name: str) -> None:
        connector.save(df, table=name, schema=schema, if_exists="replace")  # TODO: adapter
    return write


def run(gold_dir: Path, analysis_dir: Path,
        writer: Callable[[pd.DataFrame, str], None], class_file: Path | None = None) -> dict[str, pd.DataFrame]:
    tables = build_all(gold_dir, analysis_dir, class_file)
    for name, df in tables.items():
        writer(df, name)
        logger.info("%-28s %9d lignes  %3d colonnes", name, len(df), df.shape[1])
    return tables


def main() -> None:
    p = argparse.ArgumentParser(description="Export de la couche Power BI")
    p.add_argument("--gold-dir", type=Path, required=True)
    p.add_argument("--analysis-dir", type=Path, required=True)
    p.add_argument("--target", choices=["csv"], default="csv")   # + sqlserver/duckdb/databricks
    p.add_argument("--out-dir", type=Path, default=Path("powerbi"))
    p.add_argument("--class-file", type=Path, default=None,
                   help="CLASS.xlsx de la Banque mondiale (région, revenu) pour les groupes de comparaison")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run(args.gold_dir, args.analysis_dir, csv_writer(args.out_dir), args.class_file)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Tables DAX à créer dans Power BI (Modélisation > Nouvelle table), sans relation :
#
#   Focus_Country = SELECTCOLUMNS(
#       FILTER(dim_country, NOT dim_country[is_aggregate]),
#       "entity_key", dim_country[entity_key], "country", dim_country[country])
#
#   Comparison_Country = SELECTCOLUMNS(
#       FILTER(dim_country, NOT dim_country[is_aggregate]),
#       "entity_key", dim_country[entity_key], "country", dim_country[country],
#       "default_group", dim_country[default_group])
# ---------------------------------------------------------------------------
