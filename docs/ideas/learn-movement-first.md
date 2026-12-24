# Learn Movement First

A proposal, 2026-12-24. Part of [How Pitchstate Should Learn](learning-design.md). The cheap checks are mixed: there is something to learn, but simple versions of it do not help to guess the next pass. It also needs more matches than there are today. Not built.

## 1. The Football Reason

Building up, going round again after a dead end, and breaking quickly after a mistake look different because 22 people move differently. Whoever can guess how everybody will move in the next few seconds must have understood which of these is going on, even without a word for it. So: learn to guess movement, and look at what had to be understood to do it.

No play is named while learning. A name such as "recycling" can be put on a group of moments afterwards, by a person, and taken off again.

## 2. The Situation

All the time, with or without the ball. That is the attraction: 45 minutes of play hold about 500 labelled passes, but every second of them shows 22 people moving.

## 3. What It Adds

One instant does not say that a defence has been running back for five seconds, that a team has gone forward three times and turned round, or that a press has just begun. It also brings together what single numbers miss: a press is several people moving at once.

## 4. How to Measure It

Take the recording: every player and the ball, from both teams, many times a second. Hide parts of it, such as three seconds of one player's path or the next three seconds of everybody's, and learn to fill them in. The short summary the network needs to do that well is the state of play.

Rudolph and Brefeld trained a network to fill in hidden parts of players' paths in professional football before showing it any labels. It then recognised situations better from only a few labelled examples (*Machine Learning* 114, 2025, [doi:10.1007/s10994-024-06647-3](https://doi.org/10.1007/s10994-024-06647-3), abstract read on 2026-12-24).

Then ask three questions of the summary:

1. Do moments it finds alike look alike to somebody who knows football? Show them as films, side by side.
2. Does it change over the seconds as play changes, or does it jump about?
3. Do the guesses in [Score Every Option](score-every-option.md) get better when they can use the summary?

## 5. What Would Prove It Wrong

If players moved on their own, there would be nothing shared to learn. The check asked where a player will be, 21,564 times, with each match judged by the other seven.

| What Is Known | Off After 1 s | Off After 3 s | Off After 5 s |
|---|---|---|---|
| Same speed, straight on | 1.31 m | 6.14 m | 12.22 m |
| The player's own place and speed | 1.23 m | 5.15 m | 9.11 m |
| and the ball | 1.21 m | 4.97 m | 8.68 m |
| and everybody else | 1.19 m | 4.81 m | 8.42 m |
| and the last five seconds | 1.13 m | 4.60 m | 8.17 m |

The ball and the others explain 13% (11 to 15%) of what a player's own movement leaves open after 3 seconds, and the last five seconds bring that to 20% (18 to 22%). There is something to learn.

**Does it help to guess the next pass? Not in a simple form.** Plain numbers for how both teams stand and move, and for how the attack has gone so far, make the [readable score](score-every-option.md) a little better: 1.3% (0.5 to 2.2%) and 0.6% (0.1 to 1.0%) less surprise. On top of a network with the design of the one that ships they add nothing (within 0.1% either way). It sees where all 22 players are and how fast they move, and that already holds most of what the last seconds did.

So there are two reasons to want this, and they should be judged separately. One is to guess better, and then it has to find what those plain numbers miss. The other is to describe how a team plays, which is worth having even if it never improves a guess.

It would count against the idea if:

- a small network did not get clearly below 4.60 m after 3 seconds on matches it has not seen;
- it paid off in neither way: the guesses did not get better than those of the network that ships, and people did not find the groups worth having.

## 6. What Could Fool Us

- **Learning the match instead of football.** A summary may only say which camera, which teams or which formation it is looking at. Judge it on other matches, and check whether it can tell matches apart.
- **Long memory may be worth little.** For the question of where the ball goes next, a rough account of the last ten seconds added 0.8% after 3 seconds and nothing after 8, once everybody's place and speed were known. Memory has to earn its place.
- **Too few matches.** The labelled ones hold about 12 hours of play without the test matches. Published work uses far more: one model that takes the player into account learned from five seasons of a national league ([arXiv:2512.17266](https://arxiv.org/abs/2512.17266), version 3, abstract read on 2026-12-24).
- **Names slipped in by the back door.** If the groups are chosen until they match the words people already use, nothing was found. Choose their number by how well movement is guessed, before anybody looks.
