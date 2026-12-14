# Color Sort

Put toy blocks and a few cups with colour labels on the desk, type `sort`, and the SO-101 puts each block
in the cup whose label matches its colour. It checks after every step, tries a failed block once more, and
tells you which blocks it sorted and why the others were left. You can add a rule, such as `only blue`.

**Preview.** The tests on 2026-12-14 used a stand-in model server, a drawn desk seen by a simulated camera,
a recording stand-in arm and the simulated SO-101 only. This app has not yet run on a real robot or a real
camera, and nothing about how well it sorts has been measured. It also depends on Tell It's pick and
calibration path, which has not run on a real SO-101 either. See "What was tested".

## What it does, honestly

1. **Look.** Once the arm is still and out of the camera's view, it takes one picture with the front camera.
   A vision model (via OpenRouter) points at the middle of each cup's opening (the cup named by its label
   colour), and finds the blocks. The
   calibration (see "Set it up") turns each pixel into a point on the desk. A block outside the work area
   is left out and the report says so; up to 12 blocks are taken per sort.
2. **Decide.** For each block, one multiple-choice question to a model, on a picture cut around that block:
   which cup colour, or `none`. Your rule goes into each question. This is the only thing a model chooses
   for a block: a cup or none. It never chooses a position, an angle, a speed or a move.
3. **Act.** For each block with a cup, the arm opens, comes down over the middle of the block's box (the
   wrist not turned), closes, lifts it to 10 cm, carries it over the matching cup and lets it go 10 cm above
   the desk. All of this motion is computed by the app and checked by the SDK's SO-101 planner before
   anything moves.
4. **Check.** After every pick the gripper must be holding something. After every drop the app looks again
   and counts a block as sorted only when it is gone from where it was on the desk, no block has shown up
   anywhere else, and no more is seen beside its cup than before. A block that showed up elsewhere may have
   fallen out of the gripper, and one beside its cup bounced off the rim: neither is counted, nor tried
   again. A detector misses a small block now and then, so a look with a surprise in it (a block missing,
   one more, one beside a cup) is checked with a second look before anything is decided; a block missed in
   two looks in a row is left out of the sort. A block that fails gets one more try, from where it is seen
   now. When the same failure comes twice in a row, the app changes approach: from then on it locates each
   block by asking the model to point at it in a close picture, instead of using the middle of its box. When
   the same failure comes twice again after that, the sort stops. Any failed check stops the whole sort: no
   fresh picture, a model call that fails or would pass the budget, more blocks on the desk than can be
   there (seen in two looks), a cup it can't see or reach, or a move the arm refuses.
5. **Report.** "Sorted 5 of 7 blocks", then each block not sorted and why. The total is the number of blocks
   found in the first look and never changes. The report, with the first picture, is saved in the app's data
   folder under `runs/<date-time>/` (`report.json` and `first.jpg`).

The app only knows a block went into the cup from where it was dropped and that it left the desk: the
camera in front can't see inside the cups.

## What it runs on

- **The SO-101 follower arm with a camera on a stand in front of it.** To sort, the app needs the front
  camera, an OpenRouter key and a calibration. Not yet run on a real arm.
- **The simulated SO-101 follower: motion only, no real sorting.** The simulated arm has no camera, so the
  app rehearses: it picks at three demo spots and drops over three demo cup spots, with no picture and no
  model call. The `rehearse` setting does the same on the real arm (no camera, key or calibration needed),
  which is a good first run with nothing on the desk.

## What was tested

All on a Mac, on 2026-12-14, with no camera, no microphone, no real robot and no real model. The tests ran
in a separate Python environment with the engine and OpenCV 4.13 (headless) added, not in the engine's own
locked environment, which has no OpenCV:

- Picks over the whole work area (every point of a 2 cm grid), drops over every place a cup may be (a 2 cm
  grid), letting go after an empty grasp, the look pose, the 12 calibration positions and the rehearsal
  spots all pass the SDK's SO-101 planner, with the motion one small step a tick at 30 Hz.
- Whole sorts on a recording stand-in arm that moves blocks the way a gripper would, with a desk drawn by a
  simulated front camera, against the SDK's stand-in OpenRouter server answering from that desk: every
  block into its cup, a block with no cup (`none`), a rule, a grasp that slips and is tried once more, a
  block that falls on the way and lands on the desk, beside its cup or outside the work area, a detector
  that misses a block once (and twice in a row), a 2 cm block the grasp misses, the change of approach after
  two identical failures, the stop after two more, the budget refusing a call before it is sent, the run
  budget, Stop during a model call, a typed `stop` during a model call, while lifting a block and while
  carrying it, a missing cup, more blocks appearing, a camera that stops, a model that is down, and a block
  outside the work area. The stand-in points at the middle of each cup's opening exactly; a real model's
  point is not measured.
- Tell It's calibration dance, run by this app on the drawn desk with the tag drawn on the gripper.
- Reading the messages, the settings, the model's boxes and choices, and the report's counts.
- Every target the app sends stays inside the arm's limits and the SDK's own safety check.
- A rehearsal on the SDK's simulated SO-101 follower, under the SDK's own `run()`.
- `monorobot build` packages it.

## What you need

- An SO-101 follower arm, and a camera on a stand in front of it looking at the desk.
- 8 to 12 toy blocks, 3 to 4 cm each way, in 3 or 4 colours. Solid, light blocks; not markers or pens. The
  tip closes 2 cm above the desk, so 2 cm blocks are expected to fail (the grasp is not measured yet).
- 2 to 4 cups, 4 to 6 cm tall and about 7 cm across, open at the top, each with a label of one colour (a
  sticker or a piece of coloured paper) on the side facing the camera.
- The calibration tag: `print-this-tag.png` from the app's data folder, printed at 100% (25 mm), taped flat
  on the gripper, facing the camera, for the calibration only.
- An OpenRouter key with a credit limit on it (a few dollars is plenty).

**The work area.** The calibration covers the outline of 6 spots at 16 and 26 cm from the arm's turning
axis, straight ahead and 40 degrees to each side. Blocks must sit at least 2 cm inside that outline; that
leaves about 15 to 23 cm out from the turning axis, and about 30 degrees to each side. Cups may sit up to
the outline's edge. Keep every block at least 5 cm from every cup's middle (closer, it is taken for part of
the cup), and blocks about 4 cm apart. Put the cups where they hide no block from the camera: with the
camera in front of the arm, cups nearer the arm and blocks further out (the layout the tests use: cups 17
cm out, blocks 22 cm out).

## Set it up

1. Install Color Sort in Robot App Store, and add your OpenRouter key to it in Settings, API keys.
2. Put the camera in front of the arm, looking down at the desk, and pick it as the arm's front camera in
   My robots.
3. For a first run, turn on `rehearse` (see Settings), clear the desk, and type `sort`: the arm shows its
   picks and drops at the demo spots. Watch that it clears the desk.
4. Turn `rehearse` off. Print the tag and tape it on the gripper; keep the desk clear. Start Color Sort: on
   the first run the arm shows the tag to the camera at 12 places, at two heights, and the app fits the
   camera. The run log says how far off the fit is; a fit off by more than 3 px or 10 mm is refused. Take
   the tag off afterwards. If you move the camera, type `calibrate`.
5. Put the cups and blocks in the work area, and type `sort`.

From a terminal:

```
monorobot pull grand-wizard-create/color-sort
monorobot robot bind hf_so101_follower --kwarg port=<port>
export OPENROUTER_API_KEY=<your key>
monorobot start color-sort
```

Replace `<port>` with your arm's USB port. robot.yaml opens the default camera as the front camera; to use
another, pick it in My robots, or give its number in a run settings file (`devices: front: kwargs:
{device_index: 1}`) with `monorobot start color-sort --binding <file>`.

## Tell it things

Type in the box in Robot App Store's Run view and press Enter. From a terminal, save your message in
`request.txt` in the app's data folder (`data/` beside the app when you run it from its folder).

- `sort`: sort every block it finds.
- `sort, only blue`, `only red and green`, `leave the yellow ones`: a sort with a rule (at most 100
  characters). A rule starts with `sort`, `only`, `leave`, `skip` or `just`; any other message (a question,
  say) moves nothing, and the run log says what to type.
- `stop`, `wait` or `halt`: the sort ends now; a model call in flight is dropped, a block in the gripper is
  let go where the arm is, and the arm goes back to its look pose.
- `calibrate`: calibrate again (after moving the camera).

## Settings

`settings.json` in the app's data folder; every key is optional, and a wrong value keeps its default (the
run log says so).

| Setting | Default | What it does |
|---|---|---|
| `bins` | `["red", "blue", "green"]` | The cups' label colours, 2 to 4 of red, orange, yellow, green, blue, purple, pink, brown, white, black, grey |
| `rehearse` | `false` | On the real arm, run the demo picks and drops with no camera and no model call |
| `sort_budget_usd` | `0.50` | The most one sort may spend on models, $0.05 to $2 |
| `run_budget_usd` | `2.00` | The most one run may spend; after it, the app starts no more sorts, $0.50 to $10 |
| `save_pictures` | `true` | Save the first picture of each sort with its report |

## What it costs

Our estimate from OpenRouter's list prices, not measured. The models are the SDK's defaults: Moondream to
point and find (Claude Sonnet if it fails) and a small decision model for each block's cup (Claude Haiku if
it fails). A sort of 12 blocks makes about 30 model calls: one per cup, one look at the start, one question
per block and one look after each drop (more with retries, second looks and the changed approach, up to
about 60). Without retries that is about 1 to 2 cents, and under $0.15 even if every look fell
back to Sonnet. Each sort stops at $0.50 (a call that could pass it is not sent, and the sort stops), each
run at $2.00, and the key's own credit limit caps everything across runs.

## Safety

- Every pick and drop is planned from fixed heights and checked by the SDK's SO-101 planner before anything
  moves: four points of the arm (the elbow, the wrist, the base of the gripper and its tip) stay at least
  15 mm above the desk, every joint stays inside its limits, and the paths between poses are checked every
  degree. Every block a model's answer leads to must lie inside the calibrated work area, or it is left
  out; a cup must lie inside the calibrated outline, or the sort stops before anything moves.
- These checks don't see the cups, the blocks, the camera stand or anything else on the desk: the arm may
  touch a cup on its way. They rely on the props sitting as "The work area" says, and on the calibration.
  Keep hands and other things out of the arm's way.
- The gripper has no force control: it closes fully on each block. Use light, solid blocks only.
- Moves run at the SDK's named speeds (45 degrees a second in the air at most, 30 carrying, 15 near the
  desk), one small step a tick.
- Stop in Robot App Store holds the arm where it is at the next tick, even while a model is thinking (the
  call is dropped). If the arm holds a block then, it keeps holding it. In a terminal, the first Ctrl+C
  ends the app and the arm folds back to rest by its own driver's path; a second Ctrl+C stops it where it
  is.
- Each picture sent to the model shows the desk, or a part of it. Don't put anything in view you don't want
  sent to OpenRouter and the model's provider.

## Limits

- Blocks only. Markers, pens and other long things are not supported in this version.
- The cup choice is a model's guess from a small picture of each block. Look-alike colours (orange and
  red, say), shadows and glare can make it wrong, and a wrong choice is not caught: the app checks that a
  block left the desk, not which cup it is in.
- The block's position comes from the middle of the box the model draws around it, read at 1.5 cm above
  the desk; a box that is off moves the grasp. The calibration accepts up to 10 mm of error.
- The drop point comes from the model pointing at the middle of each cup's opening, read 5 cm above the
  desk. A cup of another height, or a point on the label or the rim, moves the drop by up to about 1 to 3
  cm, and the block may hit the rim. Where a real model points, and so the drop point, is not measured.
- A block the detector misses on the look right after its drop looks gone, and is counted as sorted. A
  block that lands beside a cup is caught only if it is seen within 5 cm of the cup's middle, or elsewhere
  on the desk.
- Blocks touching each other, stacked, or lying against a cup may be found as one, or grasped badly.
- It never looks inside a cup, and never takes a block back out.
- One camera pose and one gripper were assumed. Tell It's grasp height (2 cm) and opening are not measured
  on a real gripper.

## Not measured yet

- How often it sorts a block on the first try, on the second, and how often the cup choice is right.
- The calibration's error, and the grasp's, on a real camera and arm.
- How long a sort takes (the planned motion of one block is about 10 seconds; the models' time is not
  measured).
- The cost of a sort.

## Stop it

In Robot App Store, press Space or Esc. In a terminal, press Ctrl+C: the arm folds back to rest. Press
Ctrl+C a second time to stop the arm where it is. Type `stop` to end a sort and keep the app running.

## Credits

Built on Tell It (our own app, Apache-2.0): its camera calibration and work area (`modules/calibration.py`),
its pick and place planning (`modules/arms.py`, cut down to the SO-101), and two small helpers, copied in
with their headers.

Inspired by r17a-marker-sort in Unitree RobotSkills (https://github.com/unitreerobotics/unitree_robotskills, commit 8385ad7, Apache-2.0). We borrowed its agent workflow: check the camera image between every step, stop the whole chain on any failed check, re-check the desk before counting an item as sorted, report unsorted items without changing the total, and change approach after two identical failures. No code, calibration data or measured values were copied. Our task (colour bins, front camera, SO-101) and our grasping are our own. Unitree is a trademark of its owner; this app is not made or endorsed by Unitree.

Not affiliated with or endorsed by Unitree.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
