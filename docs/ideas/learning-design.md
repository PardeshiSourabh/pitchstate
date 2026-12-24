# How Pitchstate Should Learn

A proposal, 2026-12-24. No model code exists for it. It has five parts, each in its own file, so each can be picked or dropped by itself.

Numbers come from cheap checks on the labels of eight SoccerTrack v2 matches. The two test matches were left out. Where a number comes from video, it says so.

## A Decision Is a Matrix

A player on the ball weighs what they could do next. Written down, that is a matrix: one row for each option, and three questions about it.

| Option | Is There Time? | Can This Player Do It? | What Is It Worth? |
|---|---|---|---|
| Pass to each teammate, on the ground or in the air | Seconds to spare before an opponent cuts it out | Their record with passes like it, with that foot | Chance of a shot soon after, if it arrives and if it does not |
| Keep it or carry it | Seconds until the nearest opponent arrives, and from which side | Their record of getting away | The same |
| Shoot, cross or clear | Seconds to get it away | Their record | The same |

The first column comes from where everybody is and how they move. The second belongs to the person. The third belongs to the situation. The network that ships already says which row an average player would pick, and does it well, so the matrix is built around it.

| Part | What It Does |
|---|---|
| [Score Every Option](score-every-option.md) | Fills in the matrix |
| [Start From the Average](start-from-the-average.md) | Learns each player's own column, and learns how to learn it |
| [First Touch](first-touch.md) | Says how the ball came and what the player made of it |
| [Answer Sooner](answer-sooner.md) | Lets the live prediction see newer positions |
| [Learn Movement First](learn-movement-first.md) | Finds the state of play instead of naming it |

## Learning How to Learn

Two different things have to be learned.

**Football** is the same for everyone: what usually happens next. It changes slowly and takes many matches.

**A person** is how one player differs from that. Most players will be seen only a few times, so this has to be quick and careful at once. It is a skill, and it can be practised: take many players, hide their later plays, and keep whichever way of learning guesses the hidden plays best. What improves is not only what is known about those players. It is how well a player who has never been seen before can be learned. Every match that anybody adds is more practice.

So a profile is never a fixed rating. It is a number, how sure that number is, and a learned rule for what the next play does to both. Between everybody and the person stands the team. It can be learned the same way, but eight matches do not show that it helps, so its step has to earn its place.

## What the Cheap Checks Say

"Surprise" below means how unlikely the method thought the thing that really happened was, averaged over all cases (log loss). Less is better.

Brackets hold the 95% range. Everything in one match is related, and the questions before and at arrival share an answer, so whole matches are the unit: one is left out at a time, and the range is widened for having only eight. Ranges published earlier the same day were about a quarter narrower. In a simulation they held the truth 86 to 89% of the time instead of 95%.

"The network" in these checks has the design of the one that ships and was taught again without the match it is judged on. Except in the comparison with the readable score, it was also given pressure and passing lanes, which the one that ships is not. An earlier comparison found next to no difference (receiver right in 46.4 against 46.2% from video).

| Question | Answer |
|---|---|
| Is the network a good judge of who gets the ball? | **Yes.** On video it beats a readable score by 2.6 points (0.9 to 4.3), and by 3.2 on the same questions from labels (1.7 to 4.6) |
| Can it be told whether a pass will arrive? | **Yes,** and nothing answers it today. The options take 8.7% off the surprise |
| Do players in the same position differ by more than chance? | **Yes,** in all six habits tried |
| Does a player's own history help the guess? | **A little.** 0.9% less surprise about who gets the ball while they keep it (0.4 to 1.4%), 1.2% about whether it arrives (0.0 to 2.5%). Another player's history does not help |
| Does the team's record on the day help? | **Not shown.** 1.0% less surprise about whether a pass arrives, but in only 4 of 8 matches (−0.8 to 2.9%) |
| Does the first touch say where the ball goes next? | **Yes, for a quick next ball:** right 14 points more often (5 to 23), from video of one half. After 1.16 seconds, which is when the live system would know, little is left |
| Do newer positions help? | **A little on video, not enough.** With a wait of 0.2 seconds instead of 0.6, the receiver is right 0.6 points more often (0.1 to 1.1). The same questions from labels gain 2.3 (0.8 to 3.9) |
| Does the way others move say where a player goes next? | **Yes.** It explains 13% (11 to 15%) of what their own movement leaves open after 3 seconds |
| Does the state of play change which teammate gets the ball? | **Not beyond what the network already sees.** Plain numbers for the shape and movement of both teams and for the attack so far add nothing to it |
| Do the score and the clock? | **Not seen** in eight matches |
| Does momentum carry over from one spell of minutes to the next? | **Not seen.** Territory, possession and completed passes in windows of 2, 5 and 10 minutes are linked no more than by chance |

"Not seen" is not proof that something does not matter. It says that eight matches do not show it, or that the network knows it already from where everybody is. Nothing should be built on these to guess better. They stay recorded, because they may still be worth having to describe how a team plays.

## Suggested Order

1. **Score Every Option** and **Start From the Average,** together. They need only what exists today, and the matrix can be put beside the film, where a person can see at a glance which number is wrong. This is where the learning about people starts.
2. **First Touch,** as part of a player's profile, once people have looked at the clips and agree with what they say.
3. **Learn Movement First,** when there are more matches. It needs the most footage and is hardest to judge.

**Answer Sooner** is parked. On video it gains 0.6 points for the receiver, and its bar is 1.0. The same questions from labels gain 2.3, so finding out where that is lost on video comes before trying it again.

## Rules for All Five

- Compare with the simplest thing that could work, on matches the method never saw, and with the network that ships on the same questions. Two ideas here looked good until that was done.
- Use only what was known when the live system would have to answer. The checks of the network broke this rule in one place: as the ball arrives it was told that the player already has it. Networks are no longer told that. The comparison with the readable score and the shorter wait have been run again. What a player's own history and the state of play add on top of the network has not.
- Compare video with labels only on exactly the same questions.
- Count matches, not questions. A gain that holds in half of the matches is not a gain.
- 128057 and 132831 helped choose the model that ships, so a final result needs matches nobody has used.
