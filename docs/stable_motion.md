# Camera motion and following controls

Use one `lab.stable_motion.StableMotion()` per window, geometry and tracking bank. At each consecutive 5 Hz tick pass the complete bank rows to `step(tick, rows)`, including held and lost rows. The return maps each surviving integer ID to three parallel forecasts. Each uses the existing global `row["xy"]` origin and contains metre coordinates at string keys `"1"`, `"2"`, `"3"` and `"5"`. All three are `None` wherever the original short forecast is absent.

The controller leaves the tracker unchanged. It checks row age against the clock, saves only observed positions and removes expired histories. A held row keeps the bank's already advanced origin and the last measured velocity estimate. It cannot trigger a braking or following adjustment. Dropouts count toward elapsed time. Neither the original velocity nor a future endpoint value enters the fit. The tracker residual gate below indirectly depends on the bank's prior velocity.

## Stable velocity

Take the componentwise median of displacement divided by elapsed seconds across pairs of observations with identical camera membership. A constant offset for each view combination cancels from these differences. The offset at the current origin remains. The scatter scale is the median Euclidean velocity deviation divided by the square root of max(1, contributing ticks − 2). This is a heuristic, since pairs share observations.

Use the last second by default. Try two seconds if fewer than four ticks contribute or speed is at most three scatter scales. With at least four recent ticks, discard a longer fit that exceeds recent speed by more than one recent scatter scale. This check limits rebounds at a stop. Treat speed at or below 1.5 scatter scales or the class floor as zero. Floors in m/s are 0.45 for motors, 0.25 for bicycles and 0.18 for pedestrians.

| Mode | Speed in m/s | Projection |
|---|---|---|
| history | unknown | Same abstention as the short forecast |
| unsupported | unknown | Hold origin when fewer than three ticks contribute |
| still | 0 | Hold origin |
| recent, wide | median vector magnitude | Continue straight at that speed |

## Braking and scene

Both controls require an observed motor vehicle with at least five contributing ticks, a repeated camera combination within the last second, bank residual at most 1.25 m and scatter scale at most max(0.55 m/s, 20% of speed). The same gates apply to a prospective leader.

**Braking** uses only the recent moving fit. Compare consecutive one-second fits sharing the boundary tick, each with at least five contributing ticks. Require a drop of at least 1 m/s and twice the sum of their scatter scales, with direction cosine at least 0.95. A middle fit from 1.6 to 0.6 s ago must have at least four contributing ticks and sit inside the central 70% of the drop. Divide the drop by the difference of median pair midpoint times. Reject deceleration above 6 m/s². Apply accepted deceleration for up to two seconds or until stopped, then coast at the remaining speed.

**Scene** checks the nearest compatible motor center at least 3 m ahead and within 1 m laterally. The follower must travel at least 1 m/s. Direction cosine must reach 0.97 when known. At rest, the leader retains its last reliable heading for up to two seconds. A vehicle first seen stationary has unknown orientation. Require the same candidate on three consecutive observed ticks, closing speed of at least 0.5 m/s and a projected gap closure within five seconds. A new candidate or missed contact restarts that count.

Assume 5 m center spacing at rest. For available distance D = max(0.5 m, gap − 5 m) and closing speed c, apply min(4 m/s², c²/(2D)) until the follower matches the projected leader speed. At each horizon keep the shorter travel distance from this response and the braking control. The `lead` field reports the influencing ID only when scene changes a forecast. Without that influence, scene equals braking.

## Limits and checks

These are design assumptions tested on invented paths. Motion blur, bias varying within a camera combination, wrong identities, turns, recent starts and low-speed travel can defeat the fit. The following rule can mistake a parked vehicle or stopped crossing vehicle for a queue and can overshoot when spacing is tight. It has no lane map, signal information, measured vehicle lengths or guarantee of collision avoidance. No forecast constitutes a warning.

From the lab worktree, run `python -B -m unittest tests.test_stable_motion` with the tracking runtime. Compare all arms on the same origins. Inspect changed forecasts, retained failures, lost motion, handoffs, holds, leader switches and unchanged cases separately. Synthetic tests cannot establish field accuracy or end-to-end latency.
