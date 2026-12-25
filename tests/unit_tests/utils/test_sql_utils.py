from unittest.mock import patch

import pytest

from datus.tools.db_tools import connector_registry
from datus.utils.constants import DBType, SQLType
from datus.utils.json_utils import llm_result2json
from datus.utils.sql_utils import (
    _WIDEST_FIELD_ORDER,
    READ_ONLY_MULTI_STATEMENT,
    READ_ONLY_NON_READ,
    READ_ONLY_WRITABLE_PRAGMA,
    _fallback_sql_type,
    _first_statement,
    _is_escaped,
    _match_dollar_tag,
    _metadata_pattern,
    deployment_read_only_refusal,
    extract_table_names,
    extract_table_names_for_scope,
    format_sql_to_pretty,
    is_single_statement,
    looks_like_sql_file_ref,
    metadata_identifier,
    normalize_sql,
    parse_context_switch,
    parse_dialect,
    parse_metadata_from_ddl,
    parse_read_dialect,
    parse_sql_statement_kind,
    parse_sql_type,
    parse_table_name_parts,
    parse_table_names_parts,
    read_workspace_sql_file,
    strip_sql_comments,
    table_name_field_order,
    validate_read_only_sql,
)

_CONNECTOR_REGISTRY_SNAPSHOT_ATTRS = (
    "_connectors",
    "_metadata",
    "_capabilities",
    "_uri_builders",
    "_context_resolvers",
)


def _snapshot_connector_registry():
    return {
        attr: {k: (set(v) if isinstance(v, set) else v) for k, v in getattr(connector_registry, attr).items()}
        for attr in _CONNECTOR_REGISTRY_SNAPSHOT_ATTRS
    }


def _restore_connector_registry(snapshots):
    for attr, saved in snapshots.items():
        live = getattr(connector_registry, attr)
        live.clear()
        live.update(saved)


@pytest.fixture(autouse=True)
def _register_test_capabilities():
    """Register capabilities for dialects used in tests."""
    snapshots = _snapshot_connector_registry()
    connector_registry.register_handlers("mysql", capabilities={"database"})
    connector_registry.register_handlers("starrocks", capabilities={"catalog", "database"})
    connector_registry.register_handlers("oracle", capabilities={"database", "schema"})
    connector_registry.register_handlers("postgresql", capabilities={"database", "schema"})
    connector_registry.register_handlers("snowflake", capabilities={"database", "schema"})
    try:
        yield
    finally:
        _restore_connector_registry(snapshots)


SQL = """create or replace TABLE GT.GT2.VARIANTS (
    "reference_name" VARCHAR(16777216),
    "start" NUMBER(38,0),
    "end" NUMBER(38,0),
    "reference_bases" VARCHAR(16777216),
    "alternate_bases" VARIANT,
    "quality" FLOAT,
    "filter" VARIANT,
    "names" VARIANT,
    "call" VARIANT,
    AA VARCHAR(16777216),
    AC VARIANT,
    AC1 NUMBER(38,0),
    AF FLOAT,
    AF1 FLOAT,
    AFR_AF FLOAT,
    AMR_AF FLOAT,
    AN NUMBER(38,0),
    ASN_AF FLOAT,
    AVGPOST FLOAT,
    CIEND VARIANT,
    CIPOS VARIANT,
    DP NUMBER(38,0),
    DP4 VARIANT,
    ERATE FLOAT,
    EUR_AF FLOAT,
    "fq" FLOAT,
    G3 VARIANT,
    HOMLEN NUMBER(38,0),
    HOMSEQ VARCHAR(16777216),
    HWE FLOAT,
    LDAF FLOAT,
    MQ NUMBER(38,0),
    PV4 VARIANT,
    RSQ FLOAT,
    SNPSOURCE VARIANT,
    SOURCE VARIANT,
    SVLEN NUMBER(38,0),
    SVTYPE VARCHAR(16777216),
    THETA FLOAT COMMENT 'This column contains the theta value for the variant.',
    VT VARCHAR(16777216) COMMENT 'This column contains the variant type for the variant.'
) COMMENT 'This table contains variant information for the reference genome.'; """


def test_parse_sql():
    table_meta = parse_metadata_from_ddl(SQL, "snowflake")
    assert table_meta["table"]["name"] == "VARIANTS"
    assert table_meta["columns"][0]["name"] == "reference_name"
    assert len(table_meta["columns"]) == 40


def test_parse_oracle():
    table_meta = parse_metadata_from_ddl(
        """CREATE TABLE "attendance" (
    "link_to_event" NVARCHAR2(512) NOT NULL,
    "link_to_member" NVARCHAR2(512) NOT NULL,
    PRIMARY KEY ("link_to_event", "link_to_member")
);""",
        "oracle",
    )
    assert table_meta["table"]["name"] == "attendance"
    assert table_meta["columns"][0]["name"] == "link_to_event"
    assert len(table_meta["columns"]) == 2


def test_parse_mysql():
    table_meta = parse_metadata_from_ddl(
        """CREATE TABLE `connected` (
`atom_id` varchar(256) NOT NULL,
`atom_id2` varchar(256) NOT NULL,
`bond_id` varchar(256) NULL,
  PRIMARY KEY (`atom_id`, `atom_id2`),
  FOREIGN KEY (`atom_id`) REFERENCES `atom`(`atom_id`),
  FOREIGN KEY (`atom_id2`) REFERENCES `atom`(`atom_id`),
  FOREIGN KEY (`bond_id`) REFERENCES `bond`(`bond_id`)
);""",
        "mysql",
    )
    assert table_meta["table"]["name"] == "connected"
    assert table_meta["columns"][0]["name"] == "atom_id"
    assert len(table_meta["columns"]) == 3


def test_parse_postgresql():
    table_meta = parse_metadata_from_ddl(
        """CREATE TABLE "trans" (
trans_id bigint NOT NULL DEFAULT '0'::bigint,
account_id bigint NULL DEFAULT '0'::bigint,
date date NULL,
type text NULL,
operation text NULL,
amount bigint NULL,
balance bigint NULL,
k_symbol text NULL,
bank text NULL,
account bigint NULL,
    PRIMARY KEY (trans_id),
    FOREIGN KEY (account_id) REFERENCES account(account_id)
);""",
        "postgres",
    )
    assert table_meta["table"]["name"] == "trans"
    assert table_meta["columns"][0]["name"] == "trans_id"
    assert len(table_meta["columns"]) == 10


def test_parse_sqlserver():
    table_meta = parse_metadata_from_ddl(
        """CREATE TABLE [schools] (
[CDSCode] nvarchar(256) NOT NULL,
[NCESDist] nvarchar(MAX) NULL,
[NCESSchool] nvarchar(MAX) NULL,
[StatusType] nvarchar(MAX) NOT NULL,
[County] nvarchar(MAX) NOT NULL,
[District] nvarchar(MAX) NOT NULL,
[School] nvarchar(MAX) NULL,
[Street] nvarchar(MAX) NULL,
[StreetAbr] nvarchar(MAX) NULL,
[City] nvarchar(MAX) NULL,
[Zip] nvarchar(MAX) NULL,
[State] nvarchar(MAX) NULL,
[MailStreet] nvarchar(MAX) NULL,
[MailStrAbr] nvarchar(MAX) NULL,
[MailCity] nvarchar(MAX) NULL,
[MailZip] nvarchar(MAX) NULL,
[MailState] nvarchar(MAX) NULL,
[Phone] nvarchar(MAX) NULL,
[Ext] nvarchar(MAX) NULL,
[Website] nvarchar(MAX) NULL,
[OpenDate] date NULL,
[ClosedDate] date NULL,
[Charter] int NULL,
[CharterNum] nvarchar(MAX) NULL,
[FundingType] nvarchar(MAX) NULL,
[DOC] nvarchar(MAX) NOT NULL,
[DOCType] nvarchar(MAX) NOT NULL,
[SOC] nvarchar(MAX) NULL,
[SOCType] nvarchar(MAX) NULL,
[EdOpsCode] nvarchar(MAX) NULL,
[EdOpsName] nvarchar(MAX) NULL,
[EILCode] nvarchar(MAX) NULL,
[EILName] nvarchar(MAX) NULL,
[GSoffered] nvarchar(MAX) NULL,
[GSserved] nvarchar(MAX) NULL,
[Virtual] nvarchar(MAX) NULL,
[Magnet] int NULL,
[Latitude] float NULL,
[Longitude] float NULL,
[AdmFName1] nvarchar(MAX) NULL,
[AdmLName1] nvarchar(MAX) NULL,
[AdmEmail1] nvarchar(MAX) NULL,
[AdmFName2] nvarchar(MAX) NULL,
[AdmLName2] nvarchar(MAX) NULL,
[AdmEmail2] nvarchar(MAX) NULL,
[AdmFName3] nvarchar(MAX) NULL,
[AdmLName3] nvarchar(MAX) NULL,
[AdmEmail3] nvarchar(MAX) NULL,
[LastUpdate] date NOT NULL,
  PRIMARY KEY ([CDSCode])
);""",
        "sqlserver",
    )
    assert table_meta["table"]["name"] == "schools"
    assert table_meta["columns"][0]["name"] == "CDSCode"
    assert len(table_meta["columns"]) == 49


def test_json_utils():
    result = llm_result2json(
        """```json
[
  {
    "table": "NOAA_HISTORIC_SEVERE_STORMS.HAIL_REPORTS",
    "score": 0.9,
    "reasons": ["contains hail storm event data", "has 'timestamp' field for time range filtering",
    "has 'latitude' and 'longitude' fields for location data"]
  },
  {
    "table": "GEO_US_BOUNDARIES.ZIP_CODES",
    "score": 0.8,
    "reasons": ["contains zip code information",
    "has 'internal_point_lat' and 'internal_point_lon' fields for location data"]
  },
  {
    "table": "NOAA_HISTORIC_SEVERE_STORMS.STORMS_2020",
    "score": 0.7,
    "reasons": ["contains storm event data", "has 'event_begin_time' field for time range filtering",
    "has 'event_latitude' and 'event_longitude' fields for location data"]
  },
  {
    "table": "NOAA_HISTORIC_SEVERE_STORMS.STORMS_2019",
    "score": 0.7,
    "reasons": ["contains storm event data", "has 'event_begin_time' field for time range filtering",
    "has 'event_latitude' and 'event_longitude' fields for location data"]
  },
  {
    "table": "NOAA_HISTORIC_SEVERE_STORMS.STORMS_2018",
    "score": 0.7,
    "reasons": ["contains storm event data", "has 'event_begin_time' field for time range filtering",
    "has 'event_latitude' and 'event_longitude' fields for location data"]
  }
]
```

### Unmatched Tables with Reasons:
```json
[
  {
    "table": "NOAA_PRELIMINARY_SEVERE_STORMS.HAIL_REPORTS",
    "reason": "excluded as per user request to not use data from hail reports table"
  },
  {
    "table": "NOAA_SIGNIFICANT_EARTHQUAKES.EARTHQUAKES",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_PRELIMINARY_SEVERE_STORMS.TORNADO_REPORTS",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_PRELIMINARY_SEVERE_STORMS.WIND_REPORTS",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_PASSIVE_BIOACOUSTIC.NCEI_AFSC_PAD_METADATA",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_PASSIVE_BIOACOUSTIC.NCEI_NEFSC_PAD_METADATA",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_PASSIVE_BIOACOUSTIC.NCEI_NRS_PAD_METADATA",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_PASSIVE_BIOACOUSTIC.NCEI_SANCTSOUND_PAD_METADATA",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_TSUNAMI.HISTORICAL_RUNUPS",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_TSUNAMI.HISTORICAL_SOURCE_EVENT",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_HURRICANES.HURRICANES",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2010",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2011",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2009",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2017",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2014",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2015",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2016",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2005",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2012",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_1662_2000",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2006",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2008",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2013",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2001_2004",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_ICOADS.ICOADS_CORE_2007",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.NWS_FORECAST_REGIONS",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.METROPOLITAN_DIVISIONS",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.COUNTIES",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.NATIONAL_OUTLINE",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.URBAN_AREAS",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.STATES",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.ADJACENT_COUNTIES",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.ADJACENT_STATES",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.CNECTA",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.COASTLINE",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.CONGRESS_DISTRICT_115",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.RAILWAYS",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.CONGRESS_DISTRICT_116",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.CBSA",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "GEO_US_BOUNDARIES.CSA",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_PIFSC_METADATA.DCLDE_2020_1705_VISUAL_SIGHTINGS",
    "reason": "not relevant to hail storm events"
  },
  {
    "table": "NOAA_PIFSC_METADATA.DCLDE_2020_1706_VISUAL_SIGHTINGS",
    "reason": "not relevant to hail storm events"
  }]
  ```
"""
    )
    assert isinstance(result, list)
    assert len(result) == 2
    matched_tables = result[0]
    unmatched_tables = result[1]
    assert len(matched_tables) == 5
    assert len(unmatched_tables) == 43
    assert matched_tables[0]["table"] == "NOAA_HISTORIC_SEVERE_STORMS.HAIL_REPORTS"
    assert matched_tables[0]["score"] == 0.9


def parse_and_assert(select_sql, expected_tables, dialect=DBType.SQLITE):
    tables = extract_table_names(select_sql, dialect, ignore_empty=True)
    assert set(tables) == set(expected_tables)
    return tables


def test_parse_by_query():
    # Example SQL statements
    example_sql = """
    SELECT T2.CustomerID, SUM(T2.Price / T2.Amount), T1.Currency FROM customers AS T1 INNER JOIN transactions_1k AS T2
    ON T1.CustomerID = T2.CustomerID
    WHERE T2.CustomerID = ( SELECT CustomerID FROM yearmonth ORDER BY Consumption DESC LIMIT 1)
    GROUP BY T2.CustomerID, T1.Currency
    """
    tables = parse_and_assert(example_sql, ["customers", "transactions_1k", "yearmonth"])
    assert sorted(tables) == [
        "customers",
        "transactions_1k",
        "yearmonth",
    ]

    snowflake_tables = parse_and_assert(
        """SELECT
  genex."case_barcode" AS "case_barcode",
  genex."sample_barcode" AS "sample_barcode",
  genex."aliquot_barcode" AS "aliquot_barcode",
  genex."HGNC_gene_symbol" AS "HGNC_gene_symbol",
  clinical_info."Variant_Type" AS "Variant_Type",
  genex."gene_id" AS "gene_id",
  genex."normalized_count" AS "normalized_count",
  genex."project_short_name" AS "project_short_name",
  clinical_info."demo__gender" AS "gender",
  clinical_info."demo__vital_status" AS "vital_status",
  clinical_info."demo__days_to_death" AS "days_to_death"
FROM (
  SELECT
    case_list."Variant_Type" AS "Variant_Type",
    case_list."case_barcode" AS "case_barcode",
    clinical."demo__gender",
    clinical."demo__vital_status",
    clinical."demo__days_to_death"
  FROM
    (SELECT
      mutation."case_barcode",
      mutation."Variant_Type"
    FROM
      "TCGA"."TCGA_VERSIONED"."SOMATIC_MUTATION_HG19_DCC_2017_02" AS mutation
    WHERE
      mutation."Hugo_Symbol" = 'CDKN2A'
      AND mutation."project_short_name" = 'TCGA-BLCA'
    GROUP BY
      mutation."case_barcode",
      mutation."Variant_Type"
    ORDER BY
      mutation."case_barcode"
    ) AS case_list /* end case_list */
  INNER JOIN
    "TCGA"."TCGA_VERSIONED"."CLINICAL_GDC_R39" AS clinical
  ON
    case_list."case_barcode" = clinical."submitter_id" /* end clinical annotation */ ) AS clinical_info
INNER JOIN
  "TCGA"."TCGA_VERSIONED"."RNASEQ_HG19_GDC_2017_02" AS genex
ON
  genex."case_barcode" = clinical_info."case_barcode"
WHERE
  genex."HGNC_gene_symbol" IN ('MDM2', 'TP53', 'CDKN1A','CCNE1')
ORDER BY
  "case_barcode",
  "HGNC_gene_symbol";
""",
        [
            "TCGA.TCGA_VERSIONED.SOMATIC_MUTATION_HG19_DCC_2017_02",
            "TCGA.TCGA_VERSIONED.CLINICAL_GDC_R39",
            "TCGA.TCGA_VERSIONED.RNASEQ_HG19_GDC_2017_02",
        ],
        dialect="snowflake",
    )
    assert sorted(snowflake_tables) == sorted(
        [
            "TCGA.TCGA_VERSIONED.SOMATIC_MUTATION_HG19_DCC_2017_02",
            "TCGA.TCGA_VERSIONED.CLINICAL_GDC_R39",
            "TCGA.TCGA_VERSIONED.RNASEQ_HG19_GDC_2017_02",
        ]
    )

    assert parse_and_assert(
        """SELECT account_id, MAX(payments) AS max_payment, MIN(payments) AS min_payment
        FROM loan GROUP BY account_id HAVING COUNT(account_id) > 1 AND (MAX(payments) - MIN(payments)) > 2;
        WITH cte AS (SELECT * FROM loan)
        SELECT * FROM cte;
        """,
        ["loan"],
        dialect="postgres",
    ) == ["loan"]


def test_parse_duckdb():
    table_meta = parse_metadata_from_ddl(
        """CREATE TABLE abc.test (
id bigint primary key,
account_id bigint null default '0',
date date null,
type text null)""",
        dialect=DBType.DUCKDB,
    )
    assert table_meta["table"]["name"] == "test"
    assert table_meta["table"]["schema_name"] == "abc"
    assert table_meta["columns"][0]["name"] == "id"
    assert len(table_meta["columns"]) == 4


def test_parse_sqlite():
    table_meta = parse_metadata_from_ddl(
        """CREATE TABLE date (
          d_datekey          INT,     -- identifier, unique id -- e.g. 19980327 (what we use)
          d_date             TEXT,  -- varchar(18), --fixed text, size 18, longest: december 22, 1998
          d_dayofweek        TEXT,  -- varchar(8), --fixed text, size 8, sunday, monday, ..., saturday)
          d_month            TEXT,  -- varchar(9), --fixed text, size 9: january, ..., december
          d_year             INT,     -- unique value 1992-1998
          d_yearmonthnum     INT,     -- numeric (yyyymm) -- e.g. 199803
          d_yearmonth        TEXT,  -- varchar(7), --fixed text, size 7: mar1998 for example
          d_daynuminweek     INT,     -- numeric 1-7
          d_daynuminmonth    INT,     -- numeric 1-31
          d_daynuminyear     INT,     -- numeric 1-366
          d_monthnuminyear   INT,     -- numeric 1-12
          d_weeknuminyear    INT,     -- numeric 1-53
          d_sellingseason    TEXT,  -- varchar(12), --text, size 12 (christmas, summer,...)
          d_lastdayinweekfl  INT,     -- 1 bit
          d_lastdayinmonthfl INT,     -- 1 bit
          d_holidayfl        INT,     -- 1 bit
          d_weekdayfl        INT,     -- 1 bit
          PRIMARY KEY (d_datekey)
          )""",
        dialect=DBType.SQLITE,
    )

    tb_info = table_meta["table"]
    assert tb_info["name"] == "date"
    assert tb_info["database_name"] == ""
    assert tb_info["schema_name"] == ""
    assert table_meta["columns"][0]["name"] == "d_datekey"
    assert len(table_meta["columns"]) == 17


def test_parse_sqlite_select():
    sql = """WITH SubQuery AS (SELECT DISTINCT T1.atom_id, T1.element, T1.molecule_id, T2.label
    FROM atom AS T1 INNER JOIN molecule AS T2 ON T1.molecule_id = T2.molecule_id WHERE T2.molecule_id = 'TR006')
    SELECT CAST(COUNT(CASE WHEN element = 'h' THEN atom_id ELSE NULL END) AS REAL) / (CASE WHEN COUNT(atom_id) = 0
    THEN NULL ELSE COUNT(atom_id) END) AS ratio, label FROM SubQuery GROUP BY label"""
    tables = extract_table_names(sql, dialect=DBType.SQLITE)
    assert set(tables) == {"atom", "molecule"}


@pytest.mark.parametrize(
    "dialect, sql",
    [
        ("mysql", "SHOW TABLES"),
        ("mysql", "SHOW VIEWS"),
        ("starrocks", "SHOW DATABASES"),
        ("trino", "SHOW MATERIALIZED VIEWS"),
        ("mysql", "SHOW TABLE STATUS"),
        ("hive", "SHOW PARTITIONS FROM"),
        ("hive", "SHOW TBLPROPERTIES"),
        ("hive", "DESCRIBE HISTORY"),
        ("hive", "DESCRIBE HISTORY sales.orders"),
        ("hive", "DESCRIBE sales.orders foo"),
        ("hive", "DESC EXTENDED FORMATTED sales.orders"),
        ("hive", "DESC TABLE EXTENDED"),
        ("mysql", "SHOW CREATE VIEW db1.v FROM db2"),
        ("starrocks", "SHOW CREATE MATERIALIZED VIEW db1.mv IN db2"),
        ("mysql", "SHOW INDEX FROM db1.t FROM db2"),
        ("mysql", "SHOW KEYS IN `db1`.`a.b` IN db2"),
        ("mysql", "SHOW INDEXES FROM sales.orders LIKE 'phone'"),
        ("mysql", "SHOW CREATE TABLE db1.t FROM db2"),
        ("mysql", "SHOW COLUMNS FROM db1.t FROM db2"),
        ("mysql", "SHOW FULL FIELDS IN db1.t IN db2"),
        ("snowflake", "SHOW COLUMNS IN TABLE db1.t FROM db2"),
        ("snowflake", "SHOW COLUMNS IN TABLE"),
        ("snowflake", "SHOW COLUMNS IN SCHEMA sales"),
        ("snowflake", "SHOW COLUMNS IN DATABASE sales"),
        ("snowflake", "SHOW COLUMNS IN ACCOUNT"),
        ("duckdb", "DESCRIBE"),
        ("duckdb", "DESCRIBE SELECT"),
        ("duckdb", "DESC (SELECT)"),
        ("duckdb", "DESCRIBE SELECT * FROM"),
        ("duckdb", "DESCRIBE WITH c AS (SELECT 1) DELETE FROM hr.salary"),
        ("mysql", "SHOW COLUMNS FROM sales.orders LIKE 1"),
        ("mysql", "SHOW COLUMNS FROM sales.orders LIKE 'phone' LIMIT 1"),
        ("mysql", "SHOW CREATE TABLE sales.orders LIKE 'phone'"),
        ("sqlite", "PRAGMA table_list"),
        ("sqlite", "PRAGMA database_list"),
        ("sqlite", "PRAGMA table_info=t"),
        ("sqlite", "PRAGMA aux.table_xinfo='orders'"),
        ("postgres", "VACUUM sales.orders"),
    ],
)
def test_sql_scope_rejects_ambiguous_metadata_and_commands(dialect, sql):
    with pytest.raises(ValueError, match="list_tables.*describe_table"):
        extract_table_names_for_scope(sql, dialect)


def test_sql_scope_preserves_show_fields_target_with_like_pattern():
    sql = "SHOW FULL FIELDS FROM `orders.daily` IN sales LIKE 'phone%'"
    assert extract_table_names_for_scope(sql, "starrocks") == [("sales", "orders.daily")]


@pytest.mark.parametrize(
    "dialect, sql",
    [
        ("mysql", "SHOW CREATE VIEW `sales`.`orders.daily`"),
        ("mysql", "SHOW FIELDS IN `orders.daily` FROM sales LIKE 'phone%'"),
        ("mysql", "SHOW FULL FIELDS IN sales.`orders.daily`"),
        ("snowflake", 'SHOW FULL COLUMNS IN TABLE sales."orders.daily"'),
        ("starrocks", "SHOW CREATE MATERIALIZED VIEW sales.`orders.daily`"),
        ("mysql", "SHOW INDEX IN `orders.daily` FROM sales"),
        ("mysql", "SHOW INDEXES FROM `orders.daily` IN sales"),
        ("mysql", "SHOW KEYS IN sales.`orders.daily`"),
        ("starrocks", "SHOW PARTITIONS FROM sales.`orders.daily`"),
        ("hive", "SHOW PARTITIONS sales.`orders.daily`"),
        ("hive", "SHOW TBLPROPERTIES sales.`orders.daily`"),
        ("hive", "DESCRIBE TABLE EXTENDED sales.`orders.daily`"),
        ("hive", "DESC FORMATTED TABLE sales.`orders.daily`"),
    ],
)
def test_sql_scope_preserves_quoted_metadata_targets(dialect, sql):
    assert extract_table_names_for_scope(sql, dialect) == [("sales", "orders.daily")]


@pytest.mark.parametrize("namespace", ["history", "extended", "formatted", "select"])
def test_describe_does_not_consume_a_namespace_as_a_modifier(namespace):
    assert extract_table_names_for_scope(f"DESCRIBE {namespace}.orders", "hive") == [(namespace, "orders")]
    assert extract_table_names_for_scope(f"DESC TABLE {namespace}.orders", "hive") == [(namespace, "orders")]


@pytest.mark.parametrize(
    "sql, expected",
    [
        ("DESCRIBE SELECT * FROM sales.orders", ["sales.orders"]),
        ("DESCRIBE SELECT * FROM hr.salary", ["hr.salary"]),
        ("DESCRIBE WITH cte AS (SELECT * FROM hr.salary) SELECT * FROM cte", ["hr.salary"]),
        ("DESC FROM sales.orders", ["sales.orders"]),
        ("DESCRIBE (SELECT * FROM hr.salary)", ["hr.salary"]),
        ("DESCRIBE VALUES (1)", []),
        ("DESCRIBE SELECT 1", []),
    ],
)
def test_describe_query_scope_checks_physical_tables(sql, expected):
    assert extract_table_names_for_scope(sql, "duckdb") == expected


@pytest.mark.parametrize(
    "sql",
    ["SELECT 1", "SELECT CURRENT_DATABASE()", "WITH q AS (SELECT 1) SELECT * FROM q", "VALUES (1)"],
)
@pytest.mark.parametrize("dialect", ["postgres", "mysql"])
def test_sql_scope_allows_table_free_queries(sql, dialect):
    assert extract_table_names_for_scope(sql, dialect) == []


@pytest.mark.parametrize(
    "dialect, sql",
    [
        ("postgres", "EXPLAIN (ANALYZE, BUFFERS) SELECT * FROM hr.salary"),
        ("mysql", "EXPLAIN SELECT * FROM hr.salary; -- plan"),
        ("sqlite", "EXPLAIN QUERY PLAN WITH q AS (SELECT * FROM hr.salary) SELECT * FROM q"),
    ],
)
def test_sql_scope_checks_explained_physical_tables(dialect, sql):
    assert extract_table_names_for_scope(sql, dialect) == ["hr.salary"]


@pytest.mark.parametrize("sql", ["EXPLAIN SELECT * FROM", "EXPLAIN SELECT", "EXPLAIN nonsense", "EXPLAIN SHOW TABLES"])
def test_sql_scope_rejects_unresolved_explain(sql):
    with pytest.raises(ValueError):
        extract_table_names_for_scope(sql, "postgres")


def test_extract_table_names():
    assert set(extract_table_names("SELECT * FROM default_catalog.bar.baz")) == {"default_catalog.bar.baz"}
    sql_three_part = "SELECT * FROM foo.bar.baz"
    sql_two_part = "SELECT * FROM foo.bar"
    assert set(extract_table_names(sql_three_part, dialect="sqlserver", ignore_empty=True)) == {"foo.bar.baz"}
    for dialect in ["sqlserver", "postgresql", "mysql", "starrocks"]:
        assert set(extract_table_names(sql_two_part, dialect=dialect, ignore_empty=True)) == {"foo.bar"}


def test_extract_table_names_adapter_hook_honors_ignore_empty(monkeypatch):
    monkeypatch.setattr(
        connector_registry,
        "get_parser_dialect",
        lambda dialect: "hive" if dialect == "flexdb" else None,
        raising=False,
    )
    monkeypatch.setattr(
        connector_registry,
        "get_identifier_parser",
        lambda dialect: (lambda identifier: identifier) if dialect == "flexdb" else None,
        raising=False,
    )

    assert extract_table_names("SELECT * FROM orders", dialect="flexdb") == ["..orders"]
    assert extract_table_names("SELECT * FROM orders", dialect="flexdb", ignore_empty=True) == ["orders"]


def test_parse_full_tables():
    table_meta = parse_table_name_parts("test.abc", dialect=DBType.DUCKDB)
    assert table_meta["schema_name"] == "test"
    assert table_meta["table_name"] == "abc"
    assert table_meta["database_name"] == ""
    assert table_meta["catalog_name"] == ""

    table_meta = parse_table_name_parts("`test`.abc", dialect="mysql")
    assert table_meta["database_name"] == "test"
    assert table_meta["table_name"] == "abc"
    assert table_meta["schema_name"] == ""
    assert table_meta["catalog_name"] == ""

    table_meta = parse_table_name_parts('''TEST_DB."test_schema"."abc"''', dialect="snowflake")
    assert table_meta["schema_name"] == "test_schema"
    assert table_meta["table_name"] == "abc"
    assert table_meta["database_name"] == "TEST_DB"
    assert table_meta["catalog_name"] == ""


def test_parse_sql_type():
    sql = """---Basic statistics and correlation
SELECT
    COUNT(*) as total_records,
    MIN(time) as start_time,
    MAX(time) as end_time,
    AVG(gold) as avg_gold,
    AVG(bitcoin) as avg_bitcoin,
    STDDEV(gold) as std_gold,
    STDDEV(bitcoin) as std_bitcoin,
    CORR(gold, bitcoin) as correlation,
    COVAR_POP(gold, bitcoin) as covariance,
    POWER(CORR(gold, bitcoin), 2) as r_squared
FROM gold_vs_bitcoin"""
    assert parse_sql_type(sql, dialect=DBType.DUCKDB) == SQLType.SELECT
    assert (
        parse_sql_type("show create table `default_catalog`.`analytics`.`sample_events`", dialect="starrocks")
        == SQLType.METADATA_SHOW
    )

    assert (
        parse_sql_type("select * from `default_catalog`.`analytics`.`sample_events`", dialect="starrocks")
        == SQLType.SELECT
    )

    assert parse_sql_type("   ", dialect=DBType.DUCKDB) == SQLType.UNKNOWN

    merge_sql = (
        "MERGE INTO target USING source ON target.id = source.id WHEN MATCHED THEN UPDATE SET value = source.value"
    )
    assert parse_sql_type(merge_sql, dialect="snowflake") == SQLType.MERGE

    assert parse_sql_type("EXPLAIN SELECT * FROM gold_vs_bitcoin", dialect=DBType.DUCKDB) == SQLType.EXPLAIN

    assert parse_sql_type("SHOW TABLES", dialect=DBType.DUCKDB) == SQLType.METADATA_SHOW

    assert parse_sql_type("SHOW CATALOGS", dialect="starrocks") == SQLType.METADATA_SHOW

    assert parse_sql_type("USE test", dialect=DBType.DUCKDB) == SQLType.CONTENT_SET
    assert parse_sql_type("USE test", dialect="mysql") == SQLType.CONTENT_SET
    assert parse_sql_type("USE test", dialect="starrocks") == SQLType.CONTENT_SET
    assert parse_sql_type(" USE test ", dialect="snowflake") == SQLType.CONTENT_SET


@pytest.mark.parametrize(
    ("sql", "violation", "sql_type"),
    [
        ("SELECT 1", None, SQLType.SELECT),
        ("SELECT 1; DROP TABLE orders", READ_ONLY_MULTI_STATEMENT, SQLType.UNKNOWN),
        ("DROP TABLE orders", READ_ONLY_NON_READ, SQLType.DDL),
        ("PRAGMA foreign_keys = OFF", READ_ONLY_WRITABLE_PRAGMA, SQLType.METADATA_SHOW),
    ],
)
def test_validate_read_only_sql(sql, violation, sql_type):
    assert validate_read_only_sql(sql, "sqlite") == (violation, sql_type)


def test_parse_sql_type_with():
    sql = """WITH hourly_data AS (
        SELECT
            EXTRACT(HOUR FROM time) as hour_of_day,
            AVG(gold) as avg_gold,
            AVG(bitcoin) as avg_bitcoin,
            CORR(gold, bitcoin) as hourly_correlation
        FROM gold_vs_bitcoin
        GROUP BY EXTRACT(HOUR FROM time)
    ),
                  rolling_corr AS (
                      SELECT
                 time,
                 CORR(gold, bitcoin) OVER (
                 ORDER BY time
                 ROWS BETWEEN 50 PRECEDING AND CURRENT ROW
                 ) as rolling_correlation_50
             FROM gold_vs_bitcoin
                 )
    SELECT
        'Hourly Analysis' as analysis_type,
        hour_of_day,
        hourly_correlation
    FROM hourly_data
    UNION ALL
    SELECT
        'Rolling Correlation' as analysis_type,
        NULL as hour_of_day,
        AVG(rolling_correlation_50) as hourly_correlation
    FROM rolling_corr
    WHERE rolling_correlation_50 IS NOT NULL;"""
    sql_type = parse_sql_type(sql, dialect=DBType.DUCKDB)
    assert sql_type == SQLType.SELECT

    sql = """with round_user as (
              select dtstatdate,
                     case
                         when mode in (401,402,403) then 'FIRST_PERSON'
                         when mode =101 then 'solo'
                         when mode =102 then 'double-row'
                         when mode in (103,603) then 'four-row'
                         end modename,
                     vplayerid,
                     sum(roundcnt) roundcnt,
                     sum(roundtime) roundtime
              from sample_activity_daily
              where ((dtstatdate between '20240326' and '20240409')
                  or (dtstatdate between '20240528' and '20240611'))
                and mode in (401,402,403,101,102,103,603)
              group by dtstatdate,
                       case when mode in (401,402,403) then 'FIRST_PERSON'
                            when mode =101 then 'solo'
                            when mode =102 then 'double-row'
                            when mode in (103,603) then 'four-row'
                           end,
                       vplayerid
          )

          select
              a.dtstatdate,
              a.modename,
              count(distinct a.vplayerid) iusernum,
              sum(a.roundcnt) roundcnt,
              sum(a.roundtime) roundtime,
              count(distinct b1.vplayerid) stay2,
              count(distinct b2.vplayerid) stay7,
              count(distinct c1.vplayerid) playstay2,
              count(distinct c2.vplayerid) playstay7
          from (
                   select * from round_user
                   where((dtstatdate between '20240326' and '20240403')
                       or (dtstatdate between '20240528' and '20240605'))
               ) a
                   left join (
              select dtstatdate,vplayerid
              from sample_login_daily
              where ((dtstatdate between '20240326' and '20240404')
                  or (dtstatdate between '20240528' and '20240606'))
                and platid =255
              group by dtstatdate,vplayerid
          ) b1
                             on a.vplayerid = b1.vplayerid and date_add(a.dtstatdate,1) = b1.dtstatdate
                   left join (
              select dtstatdate,vplayerid
              from sample_login_daily
              where ((dtstatdate between '20240326' and '20240409') or (dtstatdate between '20240528' and '20240611'))
                and platid =255
              group by dtstatdate,vplayerid
          ) b2
                             on a.vplayerid = b2.vplayerid and date_add(a.dtstatdate,6) = b2.dtstatdate
                   left join round_user c1
                             on a.vplayerid = c1.vplayerid and date_add(a.dtstatdate,1) = c1.dtstatdate
                                 and a.modename= c1.modename
                   left join round_user c2
                             on a.vplayerid = c2.vplayerid and date_add(a.dtstatdate,6) = c2.dtstatdate
                                 and a.modename= c2.modename
          group by a.dtstatdate,a.modename
    """
    sql_type = parse_sql_type(sql, dialect="starrocks")
    assert sql_type == SQLType.SELECT

    sql_type = parse_sql_type(
        """WITH action_films AS (
        SELECT
            f.title,
            f.length
        FROM
            film f
                INNER JOIN film_category fc USING (film_id)
                INNER JOIN category c USING(category_id)
        WHERE
            c.name = 'Action'
    )
    SELECT * FROM action_films;""",
        dialect="postgresql",
    )
    assert sql_type == SQLType.SELECT


def test_parse_sql_type_union_statement():
    sql = "SELECT 1 UNION SELECT 2"
    assert parse_sql_type(sql, dialect=DBType.DUCKDB) == SQLType.SELECT


def test_parse_sql_type_wrapped_select():
    sql = "(WITH cte AS (SELECT 1) SELECT * FROM cte)"
    assert parse_sql_type(sql, dialect=DBType.DUCKDB) == SQLType.SELECT


def test_parse_context_switch_duckdb():
    # simple and fuzzy
    result = parse_context_switch("USE analytics;", dialect=DBType.DUCKDB)
    assert result == {
        "command": "USE",
        "target": "schema",
        "catalog_name": "",
        "database_name": "",
        "schema_name": "analytics",
        "fuzzy": True,
        "raw": "USE analytics",
    }
    # full
    result = parse_context_switch("use sales.analytics", dialect=DBType.DUCKDB)
    assert result == {
        "command": "USE",
        "target": "schema",
        "catalog_name": "",
        "database_name": "sales",
        "schema_name": "analytics",
        "fuzzy": False,
        "raw": "use sales.analytics",
    }


def test_parse_context_switch_mysql():
    result = parse_context_switch("USE `orders`", dialect="mysql")
    assert result == {
        "command": "USE",
        "target": "database",
        "catalog_name": "",
        "database_name": "orders",
        "schema_name": "",
        "fuzzy": False,
        "raw": "USE `orders`",
    }

    result = parse_context_switch("USE orders", dialect="mysql")
    assert result == {
        "command": "USE",
        "target": "database",
        "catalog_name": "",
        "database_name": "orders",
        "schema_name": "",
        "fuzzy": False,
        "raw": "USE orders",
    }


def test_parse_context_switch_starrocks():
    # set_catalog
    result = parse_context_switch("SET catalog lakehouse", dialect="starrocks")
    assert result == {
        "command": "SET",
        "target": "catalog",
        "catalog_name": "lakehouse",
        "database_name": "",
        "schema_name": "",
        "fuzzy": False,
        "raw": "SET catalog lakehouse",
    }

    # datalog.db
    result = parse_context_switch("USE lakehouse.sales", dialect="starrocks")
    assert result == {
        "command": "USE",
        "target": "database",
        "catalog_name": "lakehouse",
        "database_name": "sales",
        "schema_name": "",
        "fuzzy": False,
        "raw": "USE lakehouse.sales",
    }

    # db
    result = parse_context_switch("USE sales", dialect="starrocks")
    assert result == {
        "command": "USE",
        "target": "database",
        "catalog_name": "",
        "database_name": "sales",
        "schema_name": "",
        "fuzzy": False,
        "raw": "USE sales",
    }


def test_parse_context_switch_snowflake():
    result = parse_context_switch("USE DATABASE analytics", dialect="snowflake")
    assert result == {
        "command": "USE",
        "target": "database",
        "catalog_name": "",
        "database_name": "analytics",
        "schema_name": "",
        "fuzzy": False,
        "raw": "USE DATABASE analytics",
    }

    result = parse_context_switch("USE analytics", dialect="snowflake")
    assert result == {
        "command": "USE",
        "target": "database",
        "catalog_name": "",
        "database_name": "analytics",
        "schema_name": "",
        "fuzzy": False,
        "raw": "USE analytics",
    }

    # db.schema
    result = parse_context_switch("USE sales.analytics", dialect="snowflake")
    assert result == {
        "command": "USE",
        "target": "schema",
        "catalog_name": "",
        "database_name": "sales",
        "schema_name": "analytics",
        "fuzzy": False,
        "raw": "USE sales.analytics",
    }
    result = parse_context_switch("USE schema sales.analytics", dialect="snowflake")
    assert result == {
        "command": "USE",
        "target": "schema",
        "catalog_name": "",
        "database_name": "sales",
        "schema_name": "analytics",
        "fuzzy": False,
        "raw": "USE schema sales.analytics",
    }

    # schema
    result = parse_context_switch("USE schema analytics", dialect="snowflake")
    assert result == {
        "command": "USE",
        "target": "schema",
        "catalog_name": "",
        "database_name": "",
        "schema_name": "analytics",
        "fuzzy": False,
        "raw": "USE schema analytics",
    }


def test_first_statement():
    sql = "INSERT INTO t VALUES ('a;b'); SELECT 1;"
    assert _first_statement(sql) == "INSERT INTO t VALUES ('a;b')"

    sql = 'INSERT INTO t VALUES ("a;b"); SELECT 1;'
    assert _first_statement(sql) == 'INSERT INTO t VALUES ("a;b")'

    sql = "SELECT 1;"
    assert _first_statement(sql) == "SELECT 1"

    sql = "DO $$ BEGIN RAISE NOTICE 'foo;'; END $$; SELECT 1;"
    assert _first_statement(sql) == "DO $$ BEGIN RAISE NOTICE 'foo;'; END $$"


class TestMetadataIdentifier:
    def test_mysql(self):
        result = metadata_identifier(database_name="mydb", table_name="t1", dialect="mysql")
        assert result == "mydb.t1"

    def test_mysql_with_catalog(self):
        # MySQL has no catalog support; catalog_name is ignored
        result = metadata_identifier(catalog_name="cat", database_name="mydb", table_name="t1", dialect="mysql")
        assert result == "mydb.t1"

    def test_starrocks(self):
        result = metadata_identifier(database_name="db", table_name="t", dialect="starrocks")
        assert result == "db.t"

    def test_oracle(self):
        result = metadata_identifier(database_name="db", schema_name="hr", table_name="emp", dialect="oracle")
        assert result == "db.hr.emp"

    def test_postgresql(self):
        result = metadata_identifier(database_name="db", schema_name="public", table_name="t", dialect="postgresql")
        assert result == "db.public.t"

    def test_snowflake(self):
        result = metadata_identifier(
            catalog_name="wh", database_name="db", schema_name="s", table_name="t", dialect="snowflake"
        )
        assert result == "db.s.t"

    def test_snowflake_no_catalog(self):
        result = metadata_identifier(database_name="db", schema_name="s", table_name="t", dialect="snowflake")
        assert result == "db.s.t"


def test_parse_table_name_parts_sqlite():
    """Cover line 212: sqlite returns ["database_name", "table_name"] mapping."""
    result = parse_table_name_parts("main.users", dialect=DBType.SQLITE)
    assert result["database_name"] == "main"
    assert result["table_name"] == "users"
    assert result.get("schema_name", "") == ""

    # Single-part table name
    result = parse_table_name_parts("users", dialect=DBType.SQLITE)
    assert result["table_name"] == "users"


def test_parse_sql_type_starrocks_metadata_none_parse():
    """Cover line 559: starrocks metadata pattern when sqlglot.parse_one returns None."""
    from unittest.mock import patch

    # sqlglot.parse_one returns None for certain unparseable starrocks metadata commands
    with patch("datus.utils.sql_utils.sqlglot.parse_one", return_value=None):
        result = parse_sql_type("SHOW CREATE TABLE db.tbl", dialect="starrocks")
        assert result == SQLType.METADATA_SHOW


def test_parse_context_switch_duckdb_set_schema():
    """Cover line 820: DuckDB SET SCHEMA without database sets fuzzy=False."""
    result = parse_context_switch("SET SCHEMA main", dialect=DBType.DUCKDB)
    assert result["command"] == "SET"
    assert result["target"] == "schema"
    assert result["schema_name"] == "main"
    assert result["database_name"] == ""
    assert result["fuzzy"] is False


# ---------------------------------------------------------------------------
# parse_read_dialect
# ---------------------------------------------------------------------------


class TestParseReadDialect:
    def test_postgres(self):
        assert parse_read_dialect("postgres") == "postgres"
        assert parse_read_dialect("postgresql") == "postgres"
        assert parse_read_dialect("redshift") == "postgres"
        assert parse_read_dialect("greenplum") == "postgres"

    def test_hive(self):
        assert parse_read_dialect("spark") == "hive"
        assert parse_read_dialect("databricks") == "hive"
        assert parse_read_dialect("hive") == "hive"
        assert parse_read_dialect("starrocks") == "hive"

    def test_tsql(self):
        assert parse_read_dialect("mssql") == "tsql"
        assert parse_read_dialect("sqlserver") == "tsql"

    def test_passthrough(self):
        assert parse_read_dialect("snowflake") == "snowflake"
        assert parse_read_dialect("mysql") == "mysql"

    def test_empty_string(self):
        assert parse_read_dialect("") == ""

    def test_whitespace_trimmed(self):
        assert parse_read_dialect("  postgres  ") == "postgres"

    def test_adapter_registered_parser_dialect(self, monkeypatch):
        monkeypatch.setattr(
            connector_registry,
            "get_parser_dialect",
            lambda dialect: "hive" if dialect == "flexdb" else None,
            raising=False,
        )
        assert parse_read_dialect("flexdb") == "hive"


# ---------------------------------------------------------------------------
# parse_dialect
# ---------------------------------------------------------------------------


class TestParseDialect:
    def test_postgres(self):
        assert parse_dialect("postgres") == "postgres"
        assert parse_dialect("postgresql") == "postgres"

    def test_adapter_registered_parser_dialect(self, monkeypatch):
        monkeypatch.setattr(
            connector_registry,
            "get_parser_dialect",
            lambda dialect: "hive" if dialect == "flexdb" else None,
            raising=False,
        )
        assert parse_dialect("flexdb") == "hive"

    def test_tsql(self):
        assert parse_dialect("mssql") == "tsql"
        assert parse_dialect("sqlserver") == "tsql"

    def test_passthrough(self):
        assert parse_dialect("snowflake") == "snowflake"
        assert parse_dialect("mysql") == "mysql"
        assert parse_dialect("duckdb") == "duckdb"


# ---------------------------------------------------------------------------
# strip_sql_comments
# ---------------------------------------------------------------------------


class TestStripSqlComments:
    def test_removes_block_comments(self):
        sql = "SELECT /* this is a comment */ 1"
        result = strip_sql_comments(sql)
        assert "comment" not in result
        assert "SELECT" in result

    def test_removes_line_comments(self):
        sql = "SELECT 1 -- this is a comment\nFROM t"
        result = strip_sql_comments(sql)
        assert "comment" not in result
        assert "FROM t" in result

    def test_multiline_block_comment(self):
        sql = "SELECT /* multi\nline\ncomment */ 1"
        result = strip_sql_comments(sql)
        assert "multi" not in result


# ---------------------------------------------------------------------------
# _is_escaped
# ---------------------------------------------------------------------------


class TestIsEscaped:
    def test_not_escaped(self):
        assert _is_escaped("abc'def", 3) is False

    def test_escaped_by_one_backslash(self):
        assert _is_escaped("abc\\'def", 4) is True

    def test_escaped_by_two_backslashes_not_escaped(self):
        # Two backslashes before = not escaped (even number)
        assert _is_escaped("abc\\\\'def", 5) is False

    def test_index_at_start(self):
        assert _is_escaped("'test", 0) is False


# ---------------------------------------------------------------------------
# _match_dollar_tag
# ---------------------------------------------------------------------------


class TestMatchDollarTag:
    def test_matches_simple_tag(self):
        text = "$$hello$$"
        tag = _match_dollar_tag(text, 0)
        assert tag == "$$"

    def test_matches_named_tag(self):
        text = "$body$hello$body$"
        tag = _match_dollar_tag(text, 0)
        assert tag == "$body$"

    def test_no_match(self):
        text = "abc"
        assert _match_dollar_tag(text, 0) is None

    def test_matches_at_offset(self):
        text = "  $$content$$"
        assert _match_dollar_tag(text, 2) == "$$"


# ---------------------------------------------------------------------------
# _first_statement - extended cases
# ---------------------------------------------------------------------------


class TestFirstStatementExtended:
    def test_backtick_quotes(self):
        sql = "SELECT `col;name` FROM t; SELECT 2"
        result = _first_statement(sql)
        assert result == "SELECT `col;name` FROM t"

    def test_bracket_quotes(self):
        sql = "SELECT [col;name] FROM t; SELECT 2"
        result = _first_statement(sql)
        assert result == "SELECT [col;name] FROM t"

    def test_escaped_single_quote(self):
        sql = "INSERT INTO t VALUES ('it\\'s ok'); SELECT 1"
        result = _first_statement(sql)
        assert "INSERT" in result

    def test_double_single_quote_escape(self):
        sql = "INSERT INTO t VALUES ('it''s ok'); SELECT 1"
        result = _first_statement(sql)
        assert "INSERT INTO t VALUES" in result

    def test_double_double_quote_escape(self):
        sql = 'INSERT INTO t VALUES ("it""s ok"); SELECT 1'
        result = _first_statement(sql)
        assert "INSERT" in result

    def test_double_backtick_escape(self):
        sql = "SELECT `col``name` FROM t; SELECT 2"
        result = _first_statement(sql)
        assert "SELECT" in result

    def test_empty_sql(self):
        assert _first_statement("") == ""

    def test_no_semicolon(self):
        sql = "SELECT 1"
        assert _first_statement(sql) == "SELECT 1"


# ---------------------------------------------------------------------------
# _fallback_sql_type
# ---------------------------------------------------------------------------


class TestFallbackSqlType:
    def test_select(self):
        assert _fallback_sql_type("SELECT * FROM t") == SQLType.SELECT

    def test_insert(self):
        assert _fallback_sql_type("INSERT INTO t VALUES (1)") == SQLType.INSERT

    def test_update(self):
        assert _fallback_sql_type("UPDATE t SET x=1") == SQLType.UPDATE

    def test_delete(self):
        assert _fallback_sql_type("DELETE FROM t") == SQLType.DELETE

    def test_ddl_create(self):
        assert _fallback_sql_type("CREATE TABLE t (id INT)") == SQLType.DDL

    def test_ddl_drop(self):
        assert _fallback_sql_type("DROP TABLE t") == SQLType.DDL

    def test_ddl_alter(self):
        assert _fallback_sql_type("ALTER TABLE t ADD COLUMN c INT") == SQLType.DDL

    def test_show(self):
        assert _fallback_sql_type("SHOW TABLES") == SQLType.METADATA_SHOW

    def test_explain(self):
        assert _fallback_sql_type("EXPLAIN SELECT * FROM t") == SQLType.EXPLAIN

    def test_use(self):
        assert _fallback_sql_type("USE mydb") == SQLType.CONTENT_SET

    def test_with_select(self):
        result = _fallback_sql_type("WITH cte AS (SELECT 1) SELECT * FROM cte")
        assert result == SQLType.SELECT

    def test_with_insert(self):
        result = _fallback_sql_type("WITH cte AS (SELECT 1) INSERT INTO t SELECT * FROM cte")
        assert result == SQLType.INSERT

    def test_empty_string(self):
        assert _fallback_sql_type("") is None

    def test_unknown_keyword(self):
        assert _fallback_sql_type("FOOBAR * FROM t") is None

    def test_values_keyword(self):
        assert _fallback_sql_type("VALUES (1, 2, 3)") == SQLType.SELECT

    def test_replace_keyword(self):
        assert _fallback_sql_type("REPLACE INTO t VALUES (1)") == SQLType.INSERT


# ---------------------------------------------------------------------------
# _metadata_pattern
# ---------------------------------------------------------------------------


class TestMetadataPattern:
    def test_matches_show(self):
        pattern = _metadata_pattern()
        assert pattern.match("SHOW TABLES")

    def test_matches_describe(self):
        pattern = _metadata_pattern()
        assert pattern.match("DESCRIBE t")

    def test_matches_pragma(self):
        pattern = _metadata_pattern()
        assert pattern.match("PRAGMA table_info(t)")

    def test_no_match_select(self):
        pattern = _metadata_pattern()
        assert not pattern.match("SELECT 1")

    def test_singleton(self):
        p1 = _metadata_pattern()
        p2 = _metadata_pattern()
        assert p1 is p2


# ---------------------------------------------------------------------------
# parse_sql_type - additional cases
# ---------------------------------------------------------------------------


class TestParseSqlTypeExtended:
    def test_empty_string(self):
        assert parse_sql_type("", "duckdb") == SQLType.UNKNOWN

    def test_none_like_input(self):
        assert parse_sql_type(None, "duckdb") == SQLType.UNKNOWN

    def test_only_whitespace(self):
        assert parse_sql_type("   ", "duckdb") == SQLType.UNKNOWN

    def test_insert_statement(self):
        assert parse_sql_type("INSERT INTO t VALUES (1)", "duckdb") == SQLType.INSERT

    def test_update_statement(self):
        assert parse_sql_type("UPDATE t SET x = 1", "duckdb") == SQLType.UPDATE

    def test_delete_statement(self):
        assert parse_sql_type("DELETE FROM t WHERE id = 1", "duckdb") == SQLType.DELETE

    def test_create_table(self):
        assert parse_sql_type("CREATE TABLE t (id INT)", "duckdb") == SQLType.DDL

    def test_drop_table(self):
        assert parse_sql_type("DROP TABLE t", "duckdb") == SQLType.DDL

    def test_alter_table(self):
        assert parse_sql_type("ALTER TABLE t ADD COLUMN c INT", "duckdb") == SQLType.DDL

    def test_use_statement_mysql(self):
        assert parse_sql_type("USE mydb", "mysql") == SQLType.CONTENT_SET

    def test_describe_duckdb(self):
        result = parse_sql_type("DESCRIBE t", "duckdb")
        assert result == SQLType.METADATA_SHOW

    def test_pragma_sqlite(self):
        result = parse_sql_type("PRAGMA table_info(t)", DBType.SQLITE)
        assert result == SQLType.METADATA_SHOW

    def test_sql_with_comments(self):
        sql = "-- This is a comment\nSELECT * FROM t"
        assert parse_sql_type(sql, "duckdb") == SQLType.SELECT

    def test_fallback_when_parse_exception(self):
        with patch("datus.utils.sql_utils.sqlglot.parse_one", side_effect=Exception("parse error")):
            result = parse_sql_type("SELECT * FROM t", "duckdb")
        # Falls back to keyword-based detection
        assert result == SQLType.SELECT

    def test_starrocks_metadata_returns_none_from_parser(self):
        with patch("datus.utils.sql_utils.sqlglot.parse_one", return_value=None):
            result = parse_sql_type("SHOW DATABASES", "starrocks")
        assert result == SQLType.METADATA_SHOW


# ---------------------------------------------------------------------------
# normalize_sql
# ---------------------------------------------------------------------------


class TestNormalizeSql:
    def test_removes_newlines(self):
        sql = "SELECT *\nFROM t\nWHERE id = 1"
        result = normalize_sql(sql)
        assert "\n" not in result
        assert "SELECT * FROM t WHERE id = 1" == result

    def test_removes_tabs(self):
        sql = "SELECT\t*\tFROM\tt"
        result = normalize_sql(sql)
        assert "\t" not in result

    def test_collapses_spaces(self):
        sql = "SELECT   *   FROM   t"
        result = normalize_sql(sql)
        assert "  " not in result

    def test_strips_leading_trailing(self):
        sql = "  SELECT 1  "
        result = normalize_sql(sql)
        assert result == "SELECT 1"

    def test_mixed_whitespace(self):
        sql = "SELECT\r\n*\r\nFROM\r\nt"
        result = normalize_sql(sql)
        assert "\r" not in result
        assert "\n" not in result


# ---------------------------------------------------------------------------
# format_sql_to_pretty
# ---------------------------------------------------------------------------


class TestFormatSqlToPretty:
    def test_formats_valid_sql(self):
        sql = "SELECT * FROM t WHERE id=1"
        result = format_sql_to_pretty(sql, "duckdb")
        assert "SELECT" in result

    def test_empty_string_passthrough(self):
        assert format_sql_to_pretty("", "duckdb") == ""

    def test_none_passthrough(self):
        assert format_sql_to_pretty(None, "duckdb") is None

    def test_fallback_on_exception(self):
        sql = "SELECT * FROM t"
        with patch("datus.utils.sql_utils.sqlglot.transpile", side_effect=Exception("parse error")):
            result = format_sql_to_pretty(sql, "duckdb")
        assert result == sql

    def test_fallback_on_empty_transpile_result(self):
        sql = "SELECT 1"
        with patch("datus.utils.sql_utils.sqlglot.transpile", return_value=[]):
            result = format_sql_to_pretty(sql, "duckdb")
        assert result == sql


# ---------------------------------------------------------------------------
# parse_table_names_parts (plural)
# ---------------------------------------------------------------------------


class TestParseTableNamesParts:
    def test_single_table(self):
        result = parse_table_names_parts(["schema.table"], dialect=DBType.DUCKDB)
        assert len(result) == 1
        assert result[0]["table_name"] == "table"

    def test_multiple_tables(self):
        result = parse_table_names_parts(["db.schema.table1", "db.schema.table2"], dialect="snowflake")
        assert len(result) == 2

    def test_empty_list(self):
        result = parse_table_names_parts([])
        assert result == []


# ---------------------------------------------------------------------------
# parse_table_name_parts - extended
# ---------------------------------------------------------------------------


class TestParseTableNamePartsExtended:
    def test_mysql_single_part(self):
        result = parse_table_name_parts("mytable", dialect="mysql")
        assert result["table_name"] == "mytable"

    def test_duckdb_three_parts(self):
        result = parse_table_name_parts("mydb.myschema.mytable", dialect=DBType.DUCKDB)
        assert result["database_name"] == "mydb"
        assert result["schema_name"] == "myschema"
        assert result["table_name"] == "mytable"

    def test_empty_string(self):
        result = parse_table_name_parts("", dialect="snowflake")
        assert result["table_name"] == ""

    def test_bracket_quoted(self):
        result = parse_table_name_parts("[mydb].[schema].[table]", dialect="sqlserver")
        assert result["table_name"] == "table"

    def test_snowflake_four_parts_excess(self):
        # More parts than expected - takes last N
        result = parse_table_name_parts("extra.catalog.db.schema.table", dialect="snowflake")
        assert result["table_name"] == "table"

    def test_adapter_identifier_parser_handles_flexible_namespaces(self, monkeypatch):
        def parser(identifier):
            parts = identifier.split(".")
            return {
                "catalog_name": "",
                "database_name": parts[0] if len(parts) > 1 else "",
                "schema_name": parts[1] if len(parts) == 3 else "",
                "table_name": parts[-1],
            }

        connector_registry.register_handlers("flexdb", capabilities={"database", "schema"})
        monkeypatch.setattr(
            connector_registry,
            "get_parser_dialect",
            lambda dialect: "hive" if dialect == "flexdb" else None,
            raising=False,
        )
        monkeypatch.setattr(
            connector_registry,
            "get_identifier_parser",
            lambda dialect: parser if dialect == "flexdb" else None,
            raising=False,
        )

        assert parse_table_name_parts("project_a.orders", "flexdb") == {
            "catalog_name": "",
            "database_name": "project_a",
            "schema_name": "",
            "table_name": "orders",
        }
        assert parse_table_name_parts("project_a.analytics.orders", "flexdb")["schema_name"] == "analytics"

    def test_adapter_identifier_parser_must_return_complete_contract(self, monkeypatch):
        monkeypatch.setattr(
            connector_registry,
            "get_identifier_parser",
            lambda dialect: (lambda identifier: {"table_name": identifier}) if dialect == "flexdb" else None,
            raising=False,
        )

        with pytest.raises(ValueError, match="must return"):
            parse_table_name_parts("orders", "flexdb")

    def test_unknown_dialect_fallback(self):
        # Unknown dialect falls through to default behavior
        result = parse_table_name_parts("a.b.c.d", dialect="unknown_dialect_xyz")
        assert result["table_name"] == "d"


# ---------------------------------------------------------------------------
# parse_context_switch - additional cases
# ---------------------------------------------------------------------------


class TestParseContextSwitchExtended:
    def test_returns_none_for_empty_input(self):
        assert parse_context_switch("", "duckdb") is None
        assert parse_context_switch(None, "duckdb") is None

    def test_returns_none_for_non_use_set(self):
        assert parse_context_switch("SELECT 1", "duckdb") is None

    def test_returns_none_for_invalid_use_expr(self):
        # USE with an expression that sqlglot can't parse as Use
        result = parse_context_switch("USE", "duckdb")
        assert result is None

    def test_set_database(self):
        result = parse_context_switch("SET DATABASE mydb", "duckdb")
        assert result["command"] == "SET"
        assert result["target"] == "database"
        assert result["database_name"] == "mydb"

    def test_set_schema_duckdb(self):
        result = parse_context_switch("SET SCHEMA main", "duckdb")
        assert result["target"] == "schema"
        assert result["schema_name"] == "main"

    def test_set_catalog(self):
        result = parse_context_switch("SET CATALOG mycat", "duckdb")
        assert result["target"] == "catalog"
        assert result["catalog_name"] == "mycat"

    def test_set_with_equals(self):
        result = parse_context_switch("SET CATALOG = mycat", "snowflake")
        assert result["catalog_name"] == "mycat"

    def test_set_with_to(self):
        result = parse_context_switch("SET CATALOG TO mycat", "snowflake")
        assert result["catalog_name"] == "mycat"

    def test_set_empty_remainder_returns_none(self):
        result = parse_context_switch("SET CATALOG", "snowflake")
        assert result is None

    def test_use_catalog_keyword(self):
        result = parse_context_switch("USE CATALOG my_catalog", "starrocks")
        assert result["target"] == "catalog"
        assert result["catalog_name"] == "my_catalog"

    def test_use_database_keyword(self):
        result = parse_context_switch("USE DATABASE mydb", "snowflake")
        assert result["target"] == "database"
        assert result["database_name"] == "mydb"

    def test_use_schema_keyword_snowflake(self):
        result = parse_context_switch("USE SCHEMA myschema", "snowflake")
        assert result["target"] == "schema"
        assert result["schema_name"] == "myschema"

    def test_set_session_database(self):
        result = parse_context_switch("SET SESSION DATABASE mydb", "snowflake")
        assert result["target"] == "database"
        assert result["database_name"] == "mydb"

    def test_generic_use_fallback(self):
        # For postgres (has schema capability), generic fallback applies
        result = parse_context_switch("USE myschema", "postgres")
        assert result["schema_name"] == "myschema"

    def test_starrocks_use_catalog_dot_db(self):
        result = parse_context_switch("USE my_catalog.my_db", "starrocks")
        assert result["target"] == "database"
        assert result["catalog_name"] == "my_catalog"
        assert result["database_name"] == "my_db"


# ---------------------------------------------------------------------------
# parse_metadata_from_ddl - edge cases
# ---------------------------------------------------------------------------


class TestParseMetadataFromDDLExtended:
    def test_malformed_sql_returns_empty(self):
        result = parse_metadata_from_ddl("NOT VALID SQL AT ALL !!!!")
        assert result["table"]["name"] == ""

    def test_empty_string_returns_empty(self):
        result = parse_metadata_from_ddl("")
        assert result["table"]["name"] == ""

    def test_mysql_backtick_names(self):
        ddl = "CREATE TABLE `my_table` (`col1` INT, `col2` VARCHAR(255))"
        result = parse_metadata_from_ddl(ddl, "mysql")
        assert result["table"]["name"] == "my_table"
        assert result["columns"][0]["name"] == "col1"

    def test_column_comment(self):
        ddl = """CREATE TABLE t (
            id INT,
            name VARCHAR(100) COMMENT 'The name field'
        )"""
        result = parse_metadata_from_ddl(ddl, "mysql")
        assert result["table"]["name"] == "t"
        name_col = next(c for c in result["columns"] if c["name"] == "name")
        assert name_col == {"name": "name", "type": "VARCHAR(100)"}


class TestLooksLikeSqlFileRef:
    """``looks_like_sql_file_ref`` separates a .sql path from inline SQL."""

    @pytest.mark.parametrize(
        "text",
        [
            "sql/session_1/query.sql",
            "query.sql",
            "  sql/q.sql  ",  # surrounding whitespace is stripped
        ],
    )
    def test_recognizes_bare_sql_path(self, text):
        assert looks_like_sql_file_ref(text) is True

    @pytest.mark.parametrize(
        "text",
        [
            "SELECT * FROM users",  # inline SQL has whitespace
            "SELECT 1",
            "SELECT * FROM test.sql",
            "SELECT\t*\tFROM\ttest.sql",
            "create table t (id int)",
            "my file.sql",  # embedded space → not a bare path
            "line1\nquery.sql",  # newline → not a single token
            "users",  # no .sql suffix
            "",
            "   ",
        ],
    )
    def test_rejects_non_file_text(self, text):
        assert looks_like_sql_file_ref(text) is False


class TestReadWorkspaceSqlFile:
    """``read_workspace_sql_file`` reads workspace-relative .sql safely."""

    def test_reads_relative_file(self, tmp_path):
        (tmp_path / "sql").mkdir()
        (tmp_path / "sql" / "q.sql").write_text("SELECT 1")
        assert read_workspace_sql_file("sql/q.sql", str(tmp_path)) == "SELECT 1"

    def test_absolute_path_raises_value_error(self, tmp_path):
        with pytest.raises(ValueError):
            read_workspace_sql_file("/etc/passwd", str(tmp_path))

    def test_dotdot_traversal_raises_value_error(self, tmp_path):
        with pytest.raises(ValueError):
            read_workspace_sql_file("../../etc/passwd", str(tmp_path))

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_workspace_sql_file("sql/missing.sql", str(tmp_path))


class TestParseSqlStatementKind:
    """Fine-grained statement kinds for the execute_sql permission gate."""

    @pytest.mark.parametrize(
        "sql,expected",
        [
            # Kinds identical to parse_sql_type values.
            ("SELECT * FROM t", "select"),
            ("WITH cte AS (SELECT 1) SELECT * FROM cte", "select"),
            ("VALUES (1), (2)", "select"),
            ("SHOW TABLES", "metadata"),
            ("DESCRIBE t", "metadata"),
            ("EXPLAIN SELECT 1", "explain"),
            ("INSERT INTO t VALUES (1)", "insert"),
            ("UPDATE t SET a = 1", "update"),
            ("DELETE FROM t WHERE id = 1", "delete"),
            ("MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET a = 1", "merge"),
            ("USE analytics", "context_set"),
            ("SET search_path = public", "context_set"),
            # DDL refined by leading keyword.
            ("CREATE TABLE t (id INT)", "create"),
            ("CREATE OR REPLACE VIEW v AS SELECT 1", "create"),
            ("CREATE TABLE t AS SELECT * FROM s", "create"),
            ("ALTER TABLE t ADD COLUMN b INT", "alter"),
            ("DROP TABLE t", "drop"),
            ("DROP VIEW IF EXISTS v", "drop"),
            ("TRUNCATE TABLE t", "truncate"),
            # Benign DDL stays in the coarse ddl bucket.
            ("COMMENT ON TABLE t IS 'x'", "ddl"),
            ("GRANT SELECT ON t TO alice", "ddl"),
            ("ANALYZE t", "ddl"),
            # sqlglot models VACUUM as a generic Command → CONTENT_SET; a
            # benign maintenance command in the write class is acceptable.
            ("VACUUM", "context_set"),
        ],
    )
    def test_kind_classification(self, sql, expected):
        assert parse_sql_statement_kind(sql, "duckdb") == expected

    def test_rename_counts_as_alter(self):
        assert parse_sql_statement_kind("RENAME TABLE t TO u", "mysql") == "alter"

    def test_replace_into_is_its_own_kind(self):
        """REPLACE deletes matched rows before inserting — must not be 'insert'."""
        assert parse_sql_statement_kind("REPLACE INTO t VALUES (1)", "mysql") == "replace"

    def test_cte_fronted_insert_is_insert(self):
        """A WITH-fronted INSERT classifies by the real statement, not 'WITH'."""
        assert parse_sql_statement_kind("WITH src AS (SELECT 1 AS a) INSERT INTO t SELECT * FROM src", "") == "insert"

    def test_multi_statement_classifies_first_only(self):
        """First-statement semantics: the tool layer's multi-statement
        rejection is the backstop for trailing statements."""
        assert parse_sql_statement_kind("SELECT 1; DROP TABLE t", "") == "select"

    def test_leading_comment_ignored(self):
        assert parse_sql_statement_kind("-- cleanup\nDROP TABLE t", "") == "drop"

    def test_empty_and_garbage_fall_to_unknown(self):
        assert parse_sql_statement_kind("", "") == "unknown"
        assert parse_sql_statement_kind("   ", "") == "unknown"
        assert parse_sql_statement_kind("FROBNICATE THE WIDGETS", "") == "unknown"

    def test_no_dialect_works_for_common_statements(self):
        """The permission hook has no dialect; the fallback must still split."""
        assert parse_sql_statement_kind("DROP TABLE t", "") == "drop"
        assert parse_sql_statement_kind("TRUNCATE TABLE t", "") == "truncate"
        assert parse_sql_statement_kind("SELECT 1", "") == "select"

    def test_case_insensitive_keywords(self):
        assert parse_sql_statement_kind("drop table t", "") == "drop"
        assert parse_sql_statement_kind("Truncate Table t", "") == "truncate"


class TestTableNameFieldOrder:
    """``table_name_field_order`` is the shape contract shared by the parser and
    by every caller that *emits* a dotted identifier (scope tokens, metadata
    identifiers)."""

    def test_mysql_has_no_schema_level(self):
        assert table_name_field_order("mysql") == ["database_name", "table_name"]

    def test_starrocks_puts_catalog_first(self):
        assert table_name_field_order("starrocks") == ["catalog_name", "database_name", "table_name"]

    def test_postgres_family_resolves_through_parse_dialect(self):
        """``postgresql`` maps to the ``postgres`` parser dialect; capabilities
        must still resolve or the order silently degrades to the widest shape."""
        assert table_name_field_order("postgresql") == ["database_name", "schema_name", "table_name"]

    def test_sqlite_is_two_segments(self):
        assert table_name_field_order(DBType.SQLITE) == ["database_name", "table_name"]

    def test_duckdb_keeps_its_schema_level(self):
        assert table_name_field_order(DBType.DUCKDB) == ["database_name", "schema_name", "table_name"]

    def test_capability_less_dialect_falls_back_to_widest_shape(self):
        """A dialect that declares no namespaces (adapter absent) must not
        collapse to a bare table name — a qualified prefix has to land in a
        namespace field so callers keep the segments they were given."""
        assert table_name_field_order("frobnicate") == [
            "catalog_name",
            "database_name",
            "schema_name",
            "table_name",
        ]

    def test_blank_dialect_is_accepted(self):
        assert table_name_field_order("") == list(_WIDEST_FIELD_ORDER)

    @pytest.mark.parametrize(
        "dialect",
        ["mysql", "starrocks", "postgresql", "snowflake", DBType.SQLITE, DBType.DUCKDB, "frobnicate"],
    )
    def test_parse_right_aligns_onto_the_declared_order(self, dialect):
        """Cross-component contract: a token built with one segment per field
        parses back with every literal in the field it was emitted for. This is
        what keeps emitted scope tokens matchable."""
        order = table_name_field_order(dialect)
        token = ".".join(field.removesuffix("_name") for field in order)

        parsed = parse_table_name_parts(token, dialect=dialect)

        assert parsed == {
            "catalog_name": "catalog" if "catalog_name" in order else "",
            "database_name": "database" if "database_name" in order else "",
            "schema_name": "schema" if "schema_name" in order else "",
            "table_name": "table",
        }

    @pytest.mark.parametrize("dialect", ["mysql", "starrocks", "postgresql", DBType.DUCKDB])
    def test_short_token_right_aligns_and_leaves_the_leading_field_empty(self, dialect):
        """The failure mode the order exists to prevent: one segment short and
        every literal shifts left by a field."""
        order = table_name_field_order(dialect)

        parsed = parse_table_name_parts("x.*", dialect=dialect)

        assert parsed[order[-2]] == "x"
        assert parsed["table_name"] == "*"
        for field in order[:-2]:
            assert parsed[field] == ""


class TestStripSqlCommentsRespectsLiterals:
    """A comment marker inside a string literal is not a comment.

    The regex version cut `SELECT 'a--b' FROM t` down to `SELECT 'a` — and
    `execute_ddl` / `execute_write` run the *stripped* text, so the truncation
    reached the database rather than staying a parsing detail.
    """

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT 'a--b' FROM t",
            "SELECT 'a/*b*/c' FROM t",
            'SELECT "col--x" FROM t',
            "SELECT 'it''s--ok' FROM t",
            "INSERT INTO t VALUES ('x;y')",
            "SELECT $$a--b$$",
            "COMMENT ON TABLE t IS 'a/*b*/c'",
        ],
    )
    def test_markers_inside_literals_survive(self, sql):
        assert strip_sql_comments(sql) == sql

    @pytest.mark.parametrize(
        "sql,expected",
        [
            ("SELECT 1 -- trailing\nFROM t", "SELECT 1  \nFROM t"),
            ("SELECT /* mid */ 1", "SELECT   1"),
            ("SELECT 1 -- unterminated", "SELECT 1  "),
            ("SELECT /* unterminated 1", "SELECT  "),
        ],
    )
    def test_real_comments_are_still_removed(self, sql, expected):
        assert strip_sql_comments(sql) == expected

    def test_a_semicolon_in_a_literal_is_not_a_second_statement(self):
        assert is_single_statement("SELECT 'a;b' FROM t") is True
        assert is_single_statement("SELECT 1; SELECT 2") is False


class TestValidateReadOnlySql:
    """The shared gate behind ``agent.sql_read_only``.

    Both ``DBFuncTool._validate_read_sql`` and the ``POST /sql/execute`` route
    call this, so a hole here is a hole in every SQL entry point at once. The
    contract is fail-closed: it returns a reason unless the input is provably a
    single read statement.
    """

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT 1",
            "select id, name from users where status = 'active'",
            "  SELECT 1  ",
            "SELECT 1;",
            "SELECT 1 ;  ",
            "-- leading comment\nSELECT 1",
            "/* block */ SELECT 1",
            "WITH t AS (SELECT 1) SELECT * FROM t",
            "SELECT 1 UNION SELECT 2",
            "(SELECT 1)",
            "EXPLAIN SELECT 1",
            "SHOW TABLES",
            "DESCRIBE users",
            "PRAGMA table_info(users)",
        ],
    )
    def test_single_read_statements_are_allowed(self, sql):
        violation, sql_type = validate_read_only_sql(sql, "sqlite")

        assert violation is None
        assert sql_type in (SQLType.SELECT, SQLType.METADATA_SHOW, SQLType.EXPLAIN)

    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO users VALUES (1)",
            "UPDATE users SET name = 'x'",
            "DELETE FROM users",
            "DROP TABLE users",
            "CREATE TABLE t (a int)",
            "ALTER TABLE users ADD COLUMN a int",
            "TRUNCATE TABLE users",
            "CREATE TABLE t AS SELECT 1",
            "GRANT SELECT ON users TO bob",
            "USE other_db",
            "SET search_path = evil",
            "CALL some_proc()",
        ],
    )
    def test_write_statements_are_refused(self, sql):
        violation, _ = validate_read_only_sql(sql, "sqlite")

        assert violation == READ_ONLY_NON_READ

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT 1; DROP TABLE users",
            "SELECT 1;DROP TABLE users",
            "SELECT 1; DROP TABLE users;",
            "  SELECT 1 ;  DELETE FROM users  ",
            "-- c\nSELECT 1; DROP TABLE users",
            "SELECT 1; SELECT 2",
        ],
    )
    def test_multi_statement_input_is_refused(self, sql):
        """The regression that motivates checking statement count HERE rather
        than delegating to ``parse_sql_type``, which classifies only the first
        statement and would read these as harmless SELECTs."""
        violation, _ = validate_read_only_sql(sql, "sqlite")

        assert violation == READ_ONLY_MULTI_STATEMENT

    def test_semicolon_inside_a_string_literal_is_not_a_second_statement(self):
        """Quote-aware splitting: a naive ``";" in sql`` check would refuse this
        valid single query."""
        violation, sql_type = validate_read_only_sql("SELECT 'a;b' AS c", "sqlite")

        assert violation is None
        assert sql_type == SQLType.SELECT

    @pytest.mark.parametrize(
        "sql",
        [
            "PRAGMA journal_mode=WAL",
            "PRAGMA journal_mode = WAL",
            "pragma synchronous=OFF",
        ],
    )
    def test_writable_pragma_is_refused_despite_classifying_as_metadata(self, sql):
        """``PRAGMA x=y`` parses as METADATA_SHOW but mutates the database, so
        the read-only type check alone would let it through."""
        violation, sql_type = validate_read_only_sql(sql, "sqlite")

        assert violation == READ_ONLY_WRITABLE_PRAGMA
        assert sql_type == SQLType.METADATA_SHOW

    @pytest.mark.parametrize("sql", ["", "   ", "-- just a comment", "/* only a block comment */"])
    def test_empty_and_comment_only_input_is_refused(self, sql):
        """Nothing to prove read-only about, so fail closed rather than passing
        an empty string down to the connector. Refused as an unclassifiable
        statement type, not as a shape violation -- there is no statement.

        ``None`` is deliberately not covered: the parameter is typed ``str`` and
        the helper raises ``TypeError`` on it. That is out of contract and fails
        loudly rather than open, which is the acceptable direction here."""
        violation, sql_type = validate_read_only_sql(sql, "sqlite")

        assert violation == READ_ONLY_NON_READ
        assert sql_type == SQLType.UNKNOWN

    @pytest.mark.parametrize("sql", ["not sql at all", "SELCT 1", "}{"])
    def test_unparseable_input_is_refused(self, sql):
        """Fail-closed: text the parser cannot classify lands on UNKNOWN, which
        is not a read-only type, so it is refused rather than forwarded."""
        violation, sql_type = validate_read_only_sql(sql, "sqlite")

        assert violation == READ_ONLY_NON_READ
        assert sql_type not in (SQLType.SELECT, SQLType.METADATA_SHOW, SQLType.EXPLAIN)

    @pytest.mark.parametrize("dialect", ["sqlite", "duckdb", "mysql", "postgresql", "starrocks", "snowflake", ""])
    def test_the_verdict_does_not_depend_on_the_dialect(self, dialect):
        """Every deployment dialect must agree on the two cases that matter, so
        hardening cannot be dialect-specific in practice."""
        assert validate_read_only_sql("SELECT 1", dialect)[0] is None
        assert validate_read_only_sql("DROP TABLE users", dialect)[0] == READ_ONLY_NON_READ

    def test_returns_the_parsed_type_alongside_the_verdict(self):
        """Callers log the type; it must be the real one, not a placeholder."""
        assert validate_read_only_sql("DROP TABLE users", "sqlite")[1] == SQLType.DDL
        assert validate_read_only_sql("INSERT INTO t VALUES (1)", "sqlite")[1] == SQLType.INSERT


class TestDeploymentReadOnlyRefusal:
    """The guard for paths that reach a connector without going through
    ``DBFuncTool`` — the workflow ``execute_sql`` node and the output tool's
    revised-SQL check.

    Those bypass every tool-layer gate, so before this the deployment-wide
    switch did not apply to them at all, and `POST /workflows/run` makes that
    pipeline API-reachable.
    """

    class _Config:
        def __init__(self, sql_read_only):
            self.sql_read_only = sql_read_only

    def test_the_switch_off_is_a_no_op(self):
        """The default posture must be untouched — this runs on the workflow
        path, which is write-capable by design."""
        assert deployment_read_only_refusal(self._Config(False), "DROP TABLE t", "sqlite") is None

    def test_a_config_without_the_attribute_is_a_no_op(self):
        """Duck-typed on purpose: several of these callers take host-supplied or
        partially built configs."""
        assert deployment_read_only_refusal(object(), "DROP TABLE t", "sqlite") is None

    @pytest.mark.parametrize("value", ["false", "no", "off", "0", ""])
    def test_a_yaml_string_false_stays_off(self, value):
        """`bool("false")` is True, so a naive cast here would refuse every
        write on a deployment that never asked to be read-only."""
        assert deployment_read_only_refusal(self._Config(value), "DROP TABLE t", "sqlite") is None

    @pytest.mark.parametrize("sql", ["SELECT 1", "SHOW TABLES", "EXPLAIN SELECT 1", "DESCRIBE users"])
    def test_reads_still_run_when_hardened(self, sql):
        assert deployment_read_only_refusal(self._Config(True), sql, "sqlite") is None

    @pytest.mark.parametrize(
        "sql",
        [
            "INSERT INTO t VALUES (1)",
            "UPDATE t SET a = 1",
            "DELETE FROM t",
            "DROP TABLE t",
            "CREATE TABLE t2 (a int)",
            "TRUNCATE TABLE t",
        ],
    )
    def test_writes_are_refused_when_hardened(self, sql):
        refusal = deployment_read_only_refusal(self._Config(True), sql, "sqlite")

        assert "agent.sql_read_only" in (refusal or "")

    @pytest.mark.parametrize("value", [True, "true", "yes", "on", "1"])
    def test_a_yaml_string_true_turns_it_on(self, value):
        refusal = deployment_read_only_refusal(self._Config(value), "DROP TABLE t", "sqlite")

        assert "agent.sql_read_only" in (refusal or "")

    def test_a_write_smuggled_behind_a_read_is_refused(self):
        """`parse_sql_type` reads only the first statement, so this arrives as a
        SELECT; the shared shape check is what catches it."""
        refusal = deployment_read_only_refusal(self._Config(True), "SELECT 1; DROP TABLE t", "sqlite")

        assert "agent.sql_read_only" in (refusal or "")

    def test_unparseable_input_is_refused(self):
        """Fail closed: a dialect syntax sqlglot cannot place must not become an
        unchecked statement."""
        refusal = deployment_read_only_refusal(self._Config(True), "%%not sql%%", "sqlite")

        assert "agent.sql_read_only" in (refusal or "")

    def test_the_message_names_the_detected_type(self):
        """An operator reading the refusal should not have to re-parse the SQL
        to learn what was rejected."""
        refusal = deployment_read_only_refusal(self._Config(True), "DROP TABLE t", "sqlite")

        assert "ddl" in refusal


class TestValidateReadOnlySqlExplain:
    """`EXPLAIN ANALYZE <write>` executes the write.

    That is what ANALYZE means in postgres and mysql: the plan is measured by
    running the statement. Classifying the whole thing as EXPLAIN and stopping
    there let `EXPLAIN ANALYZE DELETE FROM orders` through every gate built on
    this helper — the tool path, `POST /sql/execute`, the MCP surface and the
    workflow guard — on a deployment whose entire promise is that no non-read
    statement may run.
    """

    _DIALECTS = ("postgres", "mysql", "sqlite", "duckdb", "")

    @pytest.mark.parametrize("dialect", _DIALECTS)
    @pytest.mark.parametrize(
        "sql",
        [
            "EXPLAIN SELECT * FROM t",
            "EXPLAIN ANALYZE SELECT * FROM t",
            "EXPLAIN QUERY PLAN SELECT 1",
            "EXPLAIN VERBOSE SELECT 1",
            "EXPLAIN (ANALYZE, BUFFERS) SELECT 1",
        ],
    )
    def test_explaining_a_read_is_still_allowed(self, sql, dialect):
        """The gate must not cost a read-only caller its query plans."""
        violation, _ = validate_read_only_sql(sql, dialect)

        assert violation is None

    @pytest.mark.parametrize("dialect", _DIALECTS)
    @pytest.mark.parametrize(
        "sql",
        [
            "EXPLAIN ANALYZE DELETE FROM orders",
            "EXPLAIN ANALYZE INSERT INTO t VALUES (1)",
            "EXPLAIN ANALYZE UPDATE t SET a = 1",
            "EXPLAIN ANALYZE DROP TABLE t",
            "EXPLAIN ANALYZE TRUNCATE TABLE t",
        ],
    )
    def test_explain_analyze_of_a_write_is_refused(self, sql, dialect):
        violation, _ = validate_read_only_sql(sql, dialect)

        assert violation == READ_ONLY_NON_READ

    @pytest.mark.parametrize(
        "sql",
        [
            "EXPLAIN (ANALYZE, BUFFERS) DELETE FROM orders",
            "EXPLAIN ANALYSE DELETE FROM orders",
            "explain analyze delete from orders",
            "EXPLAIN   ANALYZE   DELETE FROM orders",
            "EXPLAIN VERBOSE INSERT INTO t VALUES (1)",
            "EXPLAIN FORMAT=JSON DELETE FROM orders",
        ],
    )
    def test_every_spelling_of_the_options_is_stripped(self, sql):
        """The option list is matched textually across dialects. Deciding on the
        ANALYZE keyword alone would mean enumerating every spelling correctly
        forever, and getting that wrong fails open."""
        violation, _ = validate_read_only_sql(sql, "postgres")

        assert violation == READ_ONLY_NON_READ

    def test_explaining_a_write_is_refused_even_without_analyze(self):
        """Conservative on purpose. Plain `EXPLAIN DELETE` only plans on
        postgres, but a read-only caller has no need to explain a write, and
        refusing on the inner statement rather than on an option keyword is the
        rule that cannot fail open."""
        violation, _ = validate_read_only_sql("EXPLAIN DELETE FROM orders", "postgres")

        assert violation == READ_ONLY_NON_READ

    def test_the_refusal_names_the_inner_statement(self):
        """`explain` would tell an operator nothing about what was attempted."""
        _, sql_type = validate_read_only_sql("EXPLAIN ANALYZE DELETE FROM orders", "postgres")

        assert sql_type == SQLType.DELETE

    @pytest.mark.parametrize("sql", ["EXPLAIN", "EXPLAIN   ", "EXPLAIN ANALYZE"])
    def test_an_explain_with_nothing_to_explain_is_refused(self, sql):
        """Fail closed: nothing was classified, so nothing was cleared."""
        violation, _ = validate_read_only_sql(sql, "postgres")

        assert violation == READ_ONLY_NON_READ

    def test_a_write_smuggled_after_an_explain_is_still_multi_statement(self):
        """The shape check runs first and stays the answer."""
        violation, _ = validate_read_only_sql("EXPLAIN SELECT 1; DROP TABLE t", "postgres")

        assert violation == READ_ONLY_MULTI_STATEMENT


class TestValidateReadOnlySqlDataModifyingCte:
    """A statement that reads at the root can still write inside it.

    PostgreSQL data-modifying CTEs are a SELECT on the outside::

        WITH deleted AS (DELETE FROM orders RETURNING *) SELECT * FROM deleted

    Classifying by root node alone called that a read and let it through every
    gate built on this helper — while it deletes the rows.
    """

    @pytest.mark.parametrize(
        "sql",
        [
            "WITH deleted AS (DELETE FROM orders RETURNING *) SELECT * FROM deleted",
            "WITH ins AS (INSERT INTO t VALUES (1) RETURNING *) SELECT * FROM ins",
            "WITH upd AS (UPDATE t SET a = 1 RETURNING *) SELECT * FROM upd",
        ],
    )
    def test_a_write_inside_a_cte_is_refused(self, sql):
        violation, _ = validate_read_only_sql(sql, "postgres")

        assert violation == READ_ONLY_NON_READ

    def test_it_is_refused_behind_an_explain_too(self):
        """Both holes compose: EXPLAIN ANALYZE of a data-modifying CTE runs the
        write and reads as a plain EXPLAIN of a SELECT."""
        sql = "EXPLAIN ANALYZE WITH d AS (DELETE FROM orders RETURNING *) SELECT * FROM d"

        violation, _ = validate_read_only_sql(sql, "postgres")

        assert violation == READ_ONLY_NON_READ

    @pytest.mark.parametrize(
        "sql",
        [
            "WITH ok AS (SELECT 1) SELECT * FROM ok",
            "WITH a AS (SELECT 1), b AS (SELECT 2) SELECT * FROM a JOIN b ON TRUE",
            "SELECT * FROM t",
            "EXPLAIN SELECT 1",
        ],
    )
    def test_ordinary_reads_are_untouched(self, sql):
        """The walk must not cost a read-only caller its ordinary CTEs — they
        are how most non-trivial analytics queries are written."""
        violation, _ = validate_read_only_sql(sql, "postgres")

        assert violation is None

    @pytest.mark.parametrize("dialect", ["postgres", "starrocks", "not_a_dialect", "totally-made-up", ""])
    def test_the_walk_survives_a_dialect_sqlglot_does_not_know(self, dialect):
        """The raw dialect name used to go straight to `parse_one`, so a name
        sqlglot rejects raised, the walk was skipped, and the CTE went through —
        the check silently did not apply to exactly the deployments whose
        dialect the classifier already has to work around."""
        sql = "WITH deleted AS (DELETE FROM orders RETURNING *) SELECT * FROM deleted"

        violation, _ = validate_read_only_sql(sql, dialect)

        assert violation == READ_ONLY_NON_READ

    @pytest.mark.parametrize("dialect", ["postgres", "not_a_dialect"])
    def test_an_unknown_dialect_does_not_refuse_ordinary_reads(self, dialect):
        """The retry must widen coverage, not turn every read into a refusal."""
        violation, _ = validate_read_only_sql("WITH ok AS (SELECT 1) SELECT * FROM ok", dialect)

        assert violation is None

    def test_unparseable_input_is_still_refused_for_being_unclassifiable(self):
        """The walk answers False on input it cannot parse, deliberately: the
        type check already refuses it, and claiming "embeds a write" would make
        the reported reason wrong."""
        violation, sql_type = validate_read_only_sql("%%not sql%%", "postgres")

        assert violation == READ_ONLY_NON_READ
        assert sql_type not in (SQLType.SELECT, SQLType.METADATA_SHOW, SQLType.EXPLAIN)


@pytest.mark.parametrize("dialect", ["trino", "starrocks"])
@pytest.mark.parametrize(
    ("sql", "allowed"),
    [
        ("SELECT ';' AS marker; -- ; comment", True),
        ("SELECT /* ; comment */ 1", True),
        ("SELECT 1; SELECT 2", False),
        ("INSERT INTO orders VALUES (1)", False),
        ("EXECUTE AS 'someone'", False),
        ("SET ROLE admin", False),
    ],
)
def test_impersonated_sql_accepts_only_one_read(dialect, sql, allowed):
    from datus.utils import sql_utils
    from datus.utils.exceptions import DatusException

    if allowed:
        sql_utils.validate_impersonation_sql(sql, dialect)
    else:
        with pytest.raises(DatusException, match="read-only"):
            sql_utils.validate_impersonation_sql(sql, dialect)
