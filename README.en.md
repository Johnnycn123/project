[简体中文](https://github.com/Johnnycn123/shared-channel-robot-control#readme-ov-file)　·　**English**

![Three pairs of transport robots share a wireless channel. Orange cones show the sensing areas.](docs/assets/shared-channel.png)

# Cooperative robot control over a shared channel

*共享信道下的多车协同控制*

**Is it worth using airtime to tell a robot how busy the channel is?**

Three pairs of indoor transport robots share one wireless channel. A leader can send a rough position estimate immediately or refine the same observation while waiting to transmit. An early queue update can help it choose, but the update can also delay the measurement. This Python simulator replays both effects and measures their combined impact on tracking error and control cost.

[Interactive replay](#interactive-replay) · [Run the example](#run-the-example) · [Findings](#findings) · [Architecture](docs/architecture.md) · [Research plan](分布式自主系统研究计划.md) · [CI results](https://github.com/Johnnycn123/shared-channel-robot-control/actions/workflows/verify.yml)

## Interactive replay

[![The 3D replay: three vehicle pairs, the radio frame on air, the arbiter queue, timeline tracks comparing both runs and the event log](docs/assets/replay.png)](https://johnnycn123.github.io/shared-channel-robot-control/showcase/?t=190.42&run=quantized&view=iso&group=1&play=0)

Step through the episode traced in section 7 of the [STUDY-001 report](docs/reports/STUDY-001.md) (bursty traffic, held-out episode 0) and compare the silent and quantized-feedback runs. Vehicle motion, every radio frame and every control tick come from the simulator records, and the export script first checks them against the trace extract committed with the report. The figure shows the quantized run at 190.42 ms: frame 18 is on air from leader to follower and arrives 7.04 ms later than in the silent run. Best viewed in a desktop browser.

[Open the replay](https://johnnycn123.github.io/shared-channel-robot-control/showcase/) · [Implementation and rerun notes (Chinese)](https://github.com/Johnnycn123/shared-channel-robot-control/blob/main/showcase/README.md)

## Run the example

Use **Python 3.10+** from the root of a Git checkout. The examples and tests run offline using the standard library.

```sh
python -B tools/run_replay.py examples/paid_feedback.json --summary
```

Changing only the second control tick can reverse the sign of the benefit. The table shows `net_gain`, the expected loss under silence minus the expected loss with a queue broadcast. Positive values favour broadcasting.

| Control ticks | Choose fast or precise up front | Allow progressive refinement |
| :--- | ---: | ---: |
| 5 µs and 8 µs | **−1/4** | −3/8 |
| 5 µs and 10 µs | **+1/8** | 0 |

When permission to transmit comes late, the broadcast moves delivery from 8 µs to 10 µs. At an 8 µs deadline the follower misses the measurement. At 10 µs it arrives just in time. See [NET-001](docs/work/NET-001.md) for the timing assumptions of this two-tick example.

<details markdown="1">
<summary><strong>Trace a measurement or calculate the value of free feedback</strong></summary>

An equal-length broadcast with no information isolates the effect of airtime. Look for `obs` in the event log. Transmission starts at 8 µs and delivery occurs at 10 µs.

```sh
python -B tools/run_replay.py examples/paid_feedback.json --run 5-8/exclusive/uninformative/fast/late
python -B tools/run_replay.py examples/channel_ab.json --summary
```

Omit `--summary` to inspect the full record. For comparison, run the exact reference calculation with instant, free queue information.

```sh
python -B tools/run_reference.py examples/two_tick.json
```

When the leader must commit to one path, advance feedback reduces optimal expected loss from `5/4` to `9/8`. With costless refinement of the same frame, both information conditions yield `9/8`. Compare the [input](examples/two_tick.json), [analytical solution](src/autonomy_lab/reference.py) and [independent enumeration](src/autonomy_lab/enumeration.py).

Append `--output runs/two_tick.json` to save a record with input and source fingerprints. Identical retries are safe. Choose a new filename for different content. Windows publishes the file with a same-directory rename. POSIX systems require hard-link support. You can also read standard output directly.

</details>

## Findings

Four studies connect individual sensing decisions to closed-loop fleet behaviour. The linked reports and review records are in Chinese.

| Report | Finding under the tested conditions | Review |
| :--- | :--- | :--- |
| [01 · Fleet control](docs/reports/STUDY-001.md) | Across 600 independent episodes, all four main groups consistently chose the precise path. Broadcasting used 3.84% of airtime and raised cost. | [Record](docs/reviews/STUDY-001.json) |
| [02 · Action choice](docs/reports/STUDY-002.md) | The fast path won on some trajectories. The precise path had lower mean cost in all 12 groups defined by information available at decision time. | [Record](docs/reviews/STUDY-002.json) |
| [03 · Refinement](docs/reports/STUDY-003.md) | In the follow-up study, the interaction between refinement and feedback fell inside the predeclared equivalence margin. Its interval crossed zero, leaving the direction unresolved. | [Record](docs/reviews/STUDY-003.json) |
| [04 · Heavy load](docs/reports/STUDY-004.md) | Across two processor speeds and two action sets, all four upper bounds on net benefit for the tested policy families fell below the engineering threshold of `0.05`. | [Record](docs/reviews/STUDY-004.json) |

**Under review**　[05 · Feedback budget](docs/reports/STUDY-005.md): the pre-selected budget of one opportunity in eight cut broadcast airtime from 3.84% to 0.48% and beat broadcasting at every opportunity, but still lost to silence. Independent acceptance is in progress; see the [task](docs/work/STUDY-005.md).

<details markdown="1">
<summary><strong>Replay individual studies and regenerate figures</strong></summary>

```sh
python -B tools/run_study.py offline --episodes 2
python -B tools/run_study2.py replay
python -B tools/run_study3.py replay --episodes 2
python -B tools/run_study4.py replay --episodes 2
python -B tools/run_study5.py replay
```

The first command prints closed-loop costs for three robot pairs. The second forces the fast and precise paths from the same decision history. The last three replay held-out episodes and compare the results field by field with the saved records.

- **STUDY-002** · Run `python -B tools/run_study2_revision.py analyze` to reproduce the revised analysis.
- **STUDY-003** · Run `python -B tools/run_study3.py analyze` for the follow-up. Add `--original` for the first design.
- **STUDY-004** · Run `python -B tools/run_study4.py analyze` for the policy-family bounds. Use `antecedent-analyze` to check the conditions or `bounds-example` for a worked example.
- **STUDY-005** · Run `python -B tools/run_study5.py analyze` for the budget comparison and the per-opportunity marginal; `python -B tools/study5_budget.py check` first verifies the frozen inputs.
- Replace `analyze` with `tables` or `figures` in each analysis command to regenerate the corresponding outputs.

</details>

## Verification and development

```sh
python -B tools/verify.py
```

- **Research** · [Context](docs/context.md) · [Feedback budget decision](docs/decisions/0007-feedback-budget.md) · [Tasks and reviews](project/state.json)
- **Development** · [Contributing](https://github.com/Johnnycn123/shared-channel-robot-control/blob/main/CONTRIBUTING.md) · [Git workflow](docs/GIT.md) · [Offline packaging check](https://github.com/Johnnycn123/shared-channel-robot-control/blob/main/CONTRIBUTING.md#发行检查)
- **Contributor guides** · [Claude](CLAUDE.md) ([decision 0009](docs/decisions/0009-claude-takeover.md)) · [Codex (historical)](AGENTS.md)
