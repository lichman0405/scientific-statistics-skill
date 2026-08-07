# Experimental Unit and Pseudo-replication

## Required resolution

Before inference, record one sentence:

> The experimental unit for this claim is ________, and the number of independent units per condition is ________.

If that sentence cannot be completed, inferential analysis is not ready.

## Materials/MOF examples

### Valid independent replication example

Three separate precursor preparations and synthesis reactions are performed under condition A, and three separately prepared reactions under condition B. Each reaction yields one batch-level BET value after a predefined measurement protocol.

- independent unit: synthesis batch;
- nominal n: 3 vs 3.

### Technical replication example

One MOF batch is measured three times by BET.

- independent synthesis n: 1;
- technical measurement count: 3;
- do not report synthesis n=3.

### Nested SEM example

One synthesis batch -> 5 SEM images -> 40 particles per image.

- particle count: 200;
- image count: 5;
- independent synthesis count: 1.

Particle measurements describe within-batch morphology but do not create 200 independent synthesis replicates.

### Repeated-measure example

The same MOF sample is measured after 0, 1, 5 and 10 adsorption cycles.

Those time/cycle observations are correlated repeated measures. v0.1 may summarize them but should not analyze them as four independent groups. Route to later repeated-measures/mixed-effects support.

## Questions to ask only when needed

1. What physical operation created an independent sample?
2. Were separate batches independently prepared from precursor weighing onward?
3. Are multiple rows repeated measurements of the same physical sample?
4. Is there a `synthesis_id`, `batch_id`, `sample_id`, `image_id` or `measurement_id`?
5. Did one batch contribute observations to multiple conditions?
6. Was treatment assignment/randomization performed at batch, aliquot, or measurement level?

## Stop conditions

Do not inferentially analyze when:

- the user cannot distinguish technical from independent replicates;
- treatment is perfectly confounded with batch and the claim requires separating them;
- repeated measures are being proposed as independent observations;
- SEM particles/PXRD points/isotherm pressure points are being counted as independent synthesis samples.
