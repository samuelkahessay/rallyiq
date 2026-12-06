# RallyIQ

RallyIQ turns a squash player's own phone recording of a match into a scored, rally-by-rally replay with movement analysis and coaching findings, all on the phone.

## People

**You**:
The player who owns the phone and is being coached; one of the two players in a Session, chosen once and then recognised.
_Avoid_: User (in analysis contexts), owner, hardcoded player names

**Opponent**:
The other player on court in a Session.
_Avoid_: Player 2, other player

**Player**:
Either person on court; You or the Opponent.
_Avoid_: Athlete, person, track

## Footage

**Session**:
One video of squash, from one Recording or one Import. A Session may hold part of a Game or several Matches.
_Avoid_: Match (as a synonym), clip, upload

**Recording**:
A Session captured live in the app, analysed while it is being filmed.
_Avoid_: Capture, live session

**Import**:
A Session created from an existing video file, analysed after the fact.
_Avoid_: Upload

**Court View**:
The camera position RallyIQ supports: behind the back wall, at any height, looking at the front wall, through any glass.
_Avoid_: Setup, angle

**Court Lock**:
The state in which the app knows where the court's floor and wall lines are in the frame, so positions can be measured in metres.
_Avoid_: Calibration (in user-facing language), homography

## Scoring structure

**Match**:
A contest between two Players made of Games; detected inside a Session, never the same thing as a Session.
_Avoid_: Session, game (lowercase, as a synonym)

**Game**:
A sequence of Rallies played to 11 points (win by two) under point-a-rally scoring.

**Rally**:
The play from a Serve until the ball is dead; every Rally awards one point.
_Avoid_: Exchange, point (as the play itself)

**Serve**:
The shot that starts a Rally, hit by the Server from a service box.

**Server**:
The Player who hits the Serve. Under point-a-rally scoring, the winner of a Rally is the Server of the next one.
_Avoid_: Hand-in

**Rally Winner**:
The Player awarded the point for a Rally.

**Score**:
Games and points for each Player at a given moment in a Session.

## Movement and play

**T**:
The intersection of the short line and the half-court line; the position a Player tries to return to between shots.

**T-Distance**:
How far a Player is from the T, in metres.

**Return to T**:
A Player's movement back towards the T after hitting a shot.

**Coverage**:
The parts of the court floor a Player occupied during a Rally or Game.

**Contact**:
A moment the ball is struck, without knowing by whom or how.
_Avoid_: Hit, onset

**Shot**:
A Contact attributed to a Player, optionally with a type (drive, drop, boast, lob, volley).

**Swing**:
A single racquet motion analysed in solo practice (Swing Studio), not part of a Match.
_Avoid_: Shot (in practice contexts)

## Output

**Live Analysis**:
Analysis that keeps pace with a Recording as it is filmed, so the results are ready when filming stops.
_Avoid_: Realtime feedback, processing

**Replay**:
A Session's video divided into Rallies, with Player tracks, a court minimap and per-Rally stats.
_Avoid_: Highlights, review video

**Finding**:
A ranked coaching observation backed by a measured number and linked to the Rallies that show it.
_Avoid_: Insight, tip, fault (user-facing)

**Cue**:
A short live or between-Rally prompt shown or spoken to a Player.
_Avoid_: Notification, alert

**Concept**:
A short coaching lesson written for RallyIQ: the core idea, why it matters, a common mistake and one line to remember. Every Finding, and every movement Cue, links to one.
_Avoid_: SquashIQ, card, tip
