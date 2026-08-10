"""FROZEN Phase 5 golden fixtures — GENERATED FILE, DO NOT EDIT BY HAND.

Regenerate with the development oracle environment:
    .\\.oracle-venv\\Scripts\\python.exe scripts\\dev\\generate_phase5_golden.py

Provenance
----------
  oracle           : pingouin
  oracle version   : 0.6.1
  ICC source       : pingouin read_dataset('icc') — Wine dataset
  Bland-Altman src : pingouin read_dataset('blandaltman')
  asserted tolerance : 1e-06 absolute

ICC CI95: pingouin 0.6.1 rounds its CI95 column to 2 decimals by
default. The generator disables that rounding, so `ci_lower` and
`ci_upper` below are the full-precision values pingouin computes
internally; `ci95_reported_*` are the numbers pingouin reports in
its public output (rounded to 2 decimals).

Bland-Altman: pingouin 0.6.1 has no standalone statistics function
(plot_blandaltman is plotting-only), so bias, SD of differences,
limits of agreement and their CIs are computed here with the exact
formulas pingouin's plot_blandaltman uses internally: diff = A - B,
bias = mean(diff), SD = std(diff, ddof=1), LoA = bias +/- 1.96 * SD,
CI(bias) = bias +/- t(0.975, n-1) * SD/sqrt(n),
CI(LoA) = LoA +/- t(0.975, n-1) * sqrt(3 * SD**2 / n).

The datasets and oracle values below are frozen literals. The
production test suite imports this module and MUST pass in an
environment where pingouin is not installed. Nothing in this file
imports pingouin.
"""

# Absolute tolerance used by the Phase 5 golden assertions.
GOLDEN_TOLERANCE = 1e-06

ORACLE = "pingouin"
ORACLE_VERSION = "0.6.1"

# ------------------------------------------------------------------
# ICC — Wine dataset (targets x raters x rating)
# ------------------------------------------------------------------

ICC_WINE_ROWS = [
    ('1', 'A', 1.0),
    ('2', 'A', 1.0),
    ('3', 'A', 3.0),
    ('4', 'A', 6.0),
    ('5', 'A', 6.0),
    ('6', 'A', 7.0),
    ('7', 'A', 8.0),
    ('8', 'A', 9.0),
    ('1', 'B', 2.0),
    ('2', 'B', 3.0),
    ('3', 'B', 8.0),
    ('4', 'B', 4.0),
    ('5', 'B', 5.0),
    ('6', 'B', 5.0),
    ('7', 'B', 7.0),
    ('8', 'B', 9.0),
    ('1', 'C', 0.0),
    ('2', 'C', 3.0),
    ('3', 'C', 1.0),
    ('4', 'C', 3.0),
    ('5', 'C', 5.0),
    ('6', 'C', 6.0),
    ('7', 'C', 7.0),
    ('8', 'C', 9.0),
    ('1', 'D', 1.0),
    ('2', 'D', 2.0),
    ('3', 'D', 4.0),
    ('4', 'D', 3.0),
    ('5', 'D', 6.0),
    ('6', 'D', 2.0),
    ('7', 'D', 9.0),
    ('8', 'D', 8.0),
]

ICC_WINE_GOLDEN = {
    'ICC(1,1)': {
        "icc": 0.7275209159,
        "F": 11.6800258565,
        "df1": 7,
        "df2": 24,
        "p_value": 2.1814e-06,
        "ci_lower": 0.4337728333,
        "ci_upper": 0.9266960293,
        "ci95_reported_lower": 0.43,
        "ci95_reported_upper": 0.93,
    },
    'ICC(A,1)': {
        "icc": 0.7276887872,
        "F": 11.7866927593,
        "df1": 7,
        "df2": 21,
        "p_value": 5.0257e-06,
        "ci_lower": 0.4344896579,
        "ci_upper": 0.9267086063,
        "ci95_reported_lower": 0.43,
        "ci95_reported_upper": 0.93,
    },
    'ICC(C,1)': {
        "icc": 0.7294865008,
        "F": 11.7866927593,
        "df1": 7,
        "df2": 21,
        "p_value": 5.0257e-06,
        "ci_lower": 0.4261460301,
        "ci_upper": 0.9278952615,
        "ci95_reported_lower": 0.43,
        "ci95_reported_upper": 0.93,
    },
    'ICC(1,k)': {
        "icc": 0.9143837512,
        "F": 11.6800258565,
        "df1": 7,
        "df2": 24,
        "p_value": 2.1814e-06,
        "ci_lower": 0.7539553231,
        "ci_upper": 0.9806078671,
        "ci95_reported_lower": 0.75,
        "ci95_reported_upper": 0.98,
    },
    'ICC(A,k)': {
        "icc": 0.9144500359,
        "F": 11.7866927593,
        "df1": 7,
        "df2": 21,
        "p_value": 5.0257e-06,
        "ci_lower": 0.7544962191,
        "ci_upper": 0.9806113878,
        "ci95_reported_lower": 0.75,
        "ci95_reported_upper": 0.98,
    },
    'ICC(C,k)': {
        "icc": 0.9151585589,
        "F": 11.7866927593,
        "df1": 7,
        "df2": 21,
        "p_value": 5.0257e-06,
        "ci_lower": 0.7481371242,
        "ci_upper": 0.9809432541,
        "ci95_reported_lower": 0.75,
        "ci95_reported_upper": 0.98,
    },
}

# ------------------------------------------------------------------
# Bland-Altman — paired two-method dataset
# ------------------------------------------------------------------

BLAND_ALTMAN_A = [
    1.0,
    5.0,
    10.0,
    20.0,
    50.0,
    40.0,
    50.0,
    60.0,
    70.0,
    80.0,
    90.0,
    100.0,
    150.0,
    200.0,
    250.0,
    300.0,
    350.0,
    400.0,
    450.0,
    500.0,
    550.0,
    600.0,
    650.0,
    700.0,
    750.0,
    800.0,
    850.0,
    900.0,
    950.0,
    1000.0,
]

BLAND_ALTMAN_B = [
    8.0,
    16.0,
    30.0,
    24.0,
    39.0,
    54.0,
    40.0,
    68.0,
    72.0,
    62.0,
    122.0,
    80.0,
    181.0,
    259.0,
    275.0,
    380.0,
    320.0,
    434.0,
    479.0,
    587.0,
    626.0,
    648.0,
    738.0,
    766.0,
    793.0,
    851.0,
    871.0,
    957.0,
    1001.0,
    960.0,
]

BLAND_ALTMAN_GOLDEN = {
    "n_pairs": 30,
    "confidence_level": 0.95,
    "agreement_multiplier": 1.96,
    "bias": -27.1666666667,
    "sd_difference": 34.8059480978,
    "loa_lower": -95.3863249384,
    "loa_upper": 41.0529916051,
    "ci_bias_lower": -40.1634212821,
    "ci_bias_upper": -14.1699120513,
    "ci_loa_lower_lower": -117.8973642658,
    "ci_loa_lower_upper": -72.875285611,
    "ci_loa_upper_lower": 18.5419522777,
    "ci_loa_upper_upper": 63.5640309325,
}
