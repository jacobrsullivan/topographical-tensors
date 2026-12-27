# Release notes: `topographical-tensors` v5.5.0

**Upgrade if you rely on `prefix_mechanics` or `static_mechanics`, the checks that every building step and the finished model stand.** At default strengths, `v5.4.1` could accept a step that falls over and, with one of the reversed parts listed in section 3, also a finished model that falls over.

## 1. Unstable models that `v5.4.1` could accept

The complete balance check solves a linear program (LP). To save time, both the certifier and the independent verifier first try shortcuts that may accept a building step without solving the LP. Several of these shortcuts did not follow the rules of the LP, so they could accept a step that the LP rejects. The table also lists two faults outside the shortcuts.

| Shortcut in `v5.4.1` | Fault | Smallest known effect |
| :--- | :--- | :--- |
| Certifier, bearing witness (`verify_two_pier_bearing_compression`), used from 40 parts on | Own, weaker limit for tipping moments inside a stud patch | Default strengths, 53 parts, table foundation: steps 47 to 52 load the joints to 1.01 to 1.16 times their limit, yet all 53 steps were reported stable, and the independent verifier returned `verified=True` |
| Certifier, plumb extension (`can_extend_plumb_primal_witness`) | Added moments about world axes to moments about the axes of a turned part, gave a hanging load the wrong sign, and treated a pair joined by studs and other connectors as one stud patch | Found only with reduced strength values: 16 wrong acceptances in about 32,900 on random assemblies |
| Certifier, plumb extension and bearing witness, on a reversed joint | Took the direction of a joint from the position of the boxes, while the LP takes it from the axis of the port. Some parts have ports whose axis points the wrong way (section 3). There the shortcut pressed where the LP pulls | Default strengths, 51 parts, `clutched_baseplate`: one `2488c01`, one `3023`, 47 `3024` and two `91405`. In two such models the finished model is at 1.38 and 1.29 times the limit. `v5.4.1` certified both, step by step and as finished models, with a claimed utilization of 0.46 and 0.83, and the verifier returned `verified=True` |
| Verifier, plumb witness (`_try_independent_plumb_prefix_witness`), used from 24 parts on (20 inside a subassembly) | Ignored the joint between a grounded part and the baseplate | Default strengths, 52 parts, `clutched_baseplate`: steps 48 to 51 are at 1.04 to 1.25 times the limit, and the verifier returned `verified=True` once the claim in the certificate said `PASS`. The certifier itself had reported `FAIL` for this model |
| Certifier, one kernel object for several models | Reused the joint table of the last model it had solved for the next one | Default strengths, 54 parts, `clutched_baseplate`: certified right after another model with 54 parts, a model whose second step is at 1.87 to 3.12 times its limit passed in four variants, and the verifier returned `verified=True` for three of them. A new kernel object refused all four. The same could happen inside one call, in a subassembly with its own build order. It needs a particular pair of models: before the correction, 2,986 certifications of random models with a reused kernel showed no difference |
| Certifier, plumb extension, on a joint under shear and pull | Friction was cut off at zero, while in the LP a pull uses up shear strength | Default strengths, 97 parts, `clutched_baseplate`: two steps at 1.001 and 1.008 times their limit passed, and the verifier returned `verified=True`. With weaker strengths up to 1.02 times |
| Certifier, `REORIENT_ASSEMBLY` | Always kept full gravity downwards and turned the sideways part around, so an assembly turned upside down was judged as if it stood upright | Two loose bricks turned upside down on a table were certified. The verifier refused them |
| Verifier, `REORIENT_ASSEMBLY` | Multiplied all weights by the length of the gravity vector | With a vector shorter than 1 as the first step, the verifier returned `verified=True` for a build order that falls, once the claims said `PASS`. With length 9.81 it refused a sound model |

What this means for existing certificates:

- A `v5.4.1` certificate with `prefix_mechanics = PASS` does not prove that every building step stands. Certify the model again with `v5.5.0`. Checking the old certificate with the `v5.5.0` verifier helps but is not enough: the tipping limit of the verifier is weaker than that of the certifier, so the verifier still accepts the build sequence of the first example.
- The finished model is checked separately. The verifier always solved the complete LP for it. The certifier did so too, except for models with 48 or more ungrounded parts on `clutched_baseplate`, where it may use the plumb extension. On a reversed joint this gave the two wrong certificates in the table. In 247 random models of that kind without a reversed joint `v5.4.1` made no wrong decision about the finished model.
- **`verified=True` does not replace the certifier, in `v5.5.0` either.** It means that the certificate fits the model and passes the weaker limits of the verifier. In a test with random models at the default strengths, 192 had at least one step that the `v5.5.0` certifier rejects. After every claim in their certificates was changed to `PASS`, the `v5.5.0` verifier accepted the build steps and the finished model in 85 of the 192. The finished models among them reached up to 3.97 times the limit of the certifier. For a certificate from someone else, run the certifier yourself.
- How many real models are affected was not measured. In 313 random whole models of the review, no wrong step was accepted.

## 2. What changed

### Balance checks

- The shortcuts now test every load against the LP row of the patch that carries it, including the patch between a grounded part and the baseplate. Where a joint has no such row, or the row points the other way than the boxes, the shortcut does not apply and the complete LP decides.
- The certifier no longer hands a joint table from one model to the next, and a pull on a joint counts against its shear strength, as in the LP.
- `REORIENT_ASSEMBLY` uses the whole gravity vector. Its length does not matter to the certifier or the verifier; a vector without a usable direction (length below 1e-6, infinite or not a number) fails the step. `SparseStaticEquilibriumValidator.evaluate` has a new argument `gravity_unit` for this.
- A grounded part that stands alone on the table is now checked against the crush limit as well. At the default strengths this changes nothing. Only the acceptance changed: the reported utilization of such a step is still 0.
- A step whose complete LP was solved and found unstable is always rejected. No shortcut can overrule it.
- New: a building step can be accepted by extending one explicit LP solution over the region of the new part. An accepted extension is a feasible point of the complete LP. It never rejects; when no such point is found, the complete LP decides.
- Large LPs on which the interior-point solver stops without a result are solved again with scaled bounds. Results still have to pass the residual checks on the unscaled LP.
- Every LP of the verifier now stops when the time budget of the verification is used up; in `v5.4.1` a single hard LP could run past it. Running out of time refuses the certificate. If interior point calls a complete LP infeasible, simplex still has to confirm it.
- Certifier: the time limit of an LP no longer counts the run time of earlier LPs in the same thread. In a long-running process `v5.4.1` could report `BUDGET_EXCEEDED` for a small model.
- `verify_model_agreement`: a sub-stud check that ran out of time no longer counts as agreement with an unstable model.
- Large free-standing models are checked faster. Single runs on a busy machine: independent verification of a castle-like model with 1,036 parts took 10 s instead of 326 s. Large regular models gain little, because one complete LP takes most of the time.

- Check of this release: 1,323 random models with 50,392 building steps were certified with the final code and compared with a separately written LP. 565 of them use parts from the whole catalogue, 506 are turned while they are built, and 35 have a reversed joint. The certifier accepted no step and no finished model that this LP rejects. It refused six models at a step that this LP accepts. This is a test, not a guarantee.

### Window, door and panel data

- `60601`, `60602` (glass), `60607`, `60608` (panes), `60621`, `60623` (doors): boxes, ports or export frames corrected to the official LDraw `.dat` files.
- `60596`, `60598`, `60599` (frames): hinge seats added. A clip in the middle of the opening, where the part has no plastic, is gone; glass could be certified hanging there.
- `15207`, `4865b` (panels): top studs removed, because the parts have none. `v5.4.1` could certify a part as held by such a stud.

### Certificate schema `1.2.0`

- Certificates of models with one of these eleven parts use schema `1.2.0`. All other certificates keep schema `1.1.1`, its digest and their bytes.
- Certificates of older schemas are still replayed with the old part data and still verify. `IndependentVerificationReport.superseded_part_data` lists the parts concerned. `accept_superseded_part_data=False` refuses them; use it for certificates that you did not make yourself, because a certificate names its own schema.
- The digest of the `1.2.0` catalogue is pinned in `release_provenance.py`: `58ffd00df089625ecc7a35392f077e18d1f682a1b39f72d31e19d65c1e52bfe4`. A supported schema without a pinned digest is refused (`no_pinned_release_catalog`).
- Under `1.2.0` the verifier joins only ports that face the same way, like the certifier.

### New options of `realize()`

The defaults keep the old output.

- `surface_part_variety="prefer_repetition"` favours repeated part types on visible faces. It only decides near ties, so the effect is small: on the 80 frozen meshes, 27 models had fewer part types, 51 the same number and 2 more.
- `part_color_mode="majority"` gives a part the most common sampled colour instead of the mean. It has no effect together with `colored_inventory`.

## 3. Part data that is still wrong

These faults are older than this release and are not corrected.

- **Top studs where the `.dat` file draws nothing.** A model can still be certified as held by such a stud. Affected are 22 curated parts: `11215`, `30044`, `30151b`, `30357`, `30367c`, `3045`, `30565`, `32530`, `3942c`, `41767`, `41768`, `44728`, `6081`, `6091`, `85080`, `87081`, `87580`, `91501`, `92593`, `99206`, `99207` and `99780`, and three compiled parts: `30140`, `33213` and `6055`. The search covered all curated parts, but of the compiled parts only those named window, door, frame, shutter or panel. The other compiled parts were not searched.
- **Reversed ports.** 27 of the 16,085 parts have a stud or socket whose axis points the wrong way through the part. The balance check pulls on such a joint where the parts press on each other. The shortcuts no longer hide this, but the result of the LP for such a joint is still not physical: a sound model can be rejected and an unsound one accepted. Among the curated parts tried as partners, wrong joints can be built with 11 of the 27: `2488c01`, `2672`, `3185`, `32072`, `32531a`, `572`, `642`, `643`, `644`, `90258` and `98287`. No such joint was found for the other 16: `23945`, `23945p01`, `27259`, `29115`, `3048a`, `3048b`, `3665a`, `3665ap01`, `3665b`, `47506`, `60474`, `72092`, `745`, `746` and the curated parts `4733` and `26604`. In `4733` and `26604`, side studs point into the brick, so nothing can be attached there (two of the four studs of `4733`, one of the two of `26604`). Pairs of two compiled parts were not tried. The scan compared port axes with the boxes of the catalogue, not with the `.dat` files.
- **`60594`** (window frame): the boxes fill part of the opening. The panes `60607` and `60608` collide with them.
- **`60616a`, `60616b`** (doors): 140 LDU high in the catalogue, while the opening of `60596` is 136 LDU high. They collide in the closed position.
- **`57895`** (glass): 80 by 140 LDU in the catalogue, while the opening of `60596` is 72 by 136 LDU. Placing it was not tried.
- **`30044`** (window): 48 LDU high in the catalogue, 64 LDU according to the `.dat` title.
- **Door thickness**: `60621` and `60623` are modelled 4 LDU thick, but the `.dat` geometry reaches 7 to 8 LDU to either side.
- [`ldraw-dat-frame-audit-v5.2.1.json`](ldraw-dat-frame-audit-v5.2.1.json) reports 0 frame errors, but it accepted the turned export frames of `60607` and `60608`. It was made with `v5.2.1` and does not describe the corrected parts.

## 4. Upgrading

- Code that lists the allowed certificate schemas or compares `catalog_sha256` itself must add `1.2.0`.
- Code that rebuilds an assembly from an older certificate with one of the corrected parts must do so inside `topo_brick.interface.part_data_corrections.legacy_part_data()`. A worker thread of a `ThreadPoolExecutor` has to enter it itself.
- Some models and build orders that `v5.4.1` certified are now rejected. This is intended.
