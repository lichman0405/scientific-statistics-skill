# v0.1 Data Contract

v0.1 accepts CSV, Excel and JSON tables. Prefer tidy/long format: one observation per row, one variable per column, explicit identifiers.

## Recommended identifiers

For materials/MOF data preserve as many as applicable:

- `synthesis_id`: independently prepared synthesis batch;
- `sample_id`: physical sample/aliquot;
- `measurement_id`: instrument measurement;
- `technical_replicate`;
- `batch` / `reagent_lot`;
- `operator`;
- `instrument`;
- `measurement_date`;
- `condition` / `treatment`.

## Recommended synthesis variables

Examples:

- temperature;
- reaction_time;
- metal precursor;
- linker;
- metal_linker_ratio;
- solvent and solvent fractions;
- modulator and modulator amount;
- water amount;
- pH;
- concentration;
- activation temperature/time.

## Recommended responses

Examples:

- yield;
- BET surface area;
- pore volume;
- particle-size summaries;
- target-phase flag or validated PXRD summary metric;
- adsorption capacity;
- selectivity;
- stability metric.

v0.1 does not treat full PXRD patterns, full adsorption isotherms or raw SEM images as ordinary independent tabular rows.

## Failure encoding

Do not encode synthesis failure as an empty cell if failure is itself an outcome. Prefer an explicit status field such as:

- `SUCCESS`;
- `NO_PRODUCT`;
- `AMORPHOUS`;
- `WRONG_PHASE`;
- `FAILED_INSTRUMENT`;
- `NOT_MEASURED`.

A property such as BET may still be missing for a failed synthesis, but the synthesis row and status should remain present.

## Units

Column names or metadata must make units explicit. Do not combine values with different units before conversion. Preserve raw values and transformation history when creating derived columns.
