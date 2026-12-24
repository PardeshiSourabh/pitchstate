# Score Every Option

A proposal, 2026-12-24. Part of [How Pitchstate Should Learn](learning-design.md). The cheap checks are done, and [a page](#the-page) shows the list beside the film. Nobody has judged it yet.

## 1. The Football Reason

Players do not choose between "a forward pass" and "a long pass". They choose between this teammate, that teammate, keeping the ball and getting rid of it. What they weigh is whether there is time, whether they can make it, and what it gains.

## 2. The Situation

Every moment somebody has the ball. In open play there are about 970 passes a match, with ten teammates to choose from each time, plus carries, shots and clearances.

## 3. What It Adds

The network that ships already gives every teammate a score, and the check below says it should go on doing so. Four things around it are missing:

- **Whether the pass arrives.** Nothing answers that today. A completed ball behind the defence is called "through", and the same ball cut out is called something else. Who it was meant for, how it was played and whether it got there become three answers.
- **The other options.** Keeping the ball, shooting and clearing get rows in the same list as the teammates. Today the kind of play and the receiver are two separate answers, which need not agree with each other.
- **A place for the person.** How good this player is at passes like this one is not in anybody's position. Here it has its own column; see [Start From the Average](start-from-the-average.md).
- **Numbers a person can argue with.** The network gives a score without a reason. Seconds to spare, distance and room stand beside it, so that somebody can point at the one that is wrong.

## 4. How to Measure It

For each teammate, 0.6 seconds before the pass: distance; seconds to spare before the first opponent reaches the line of the pass; room around them; the way both are running; and how often a team shoots within 15 seconds from a spot like that.

The labels never say who a failed pass was meant for, only which of 18 zones of the pitch it ended in. In the check below every teammate therefore stays possible for a failed pass, each as much as they were likely to be picked. The recording can do better, because the ball's path as it leaves the foot points at somebody. On the half recorded so far, a rule with two numbers and no training, the angle to that path and the distance, picks the labelled receiver for 80% of 318 completed passes. The live system sees less. After one pass in eight its ball is soon further away than any kick could send it, because something else was taken for the ball, and such a path is not used. The others, read 0.4 seconds after the pass, still pick the right one for 75% of 1,455. The limit is 36 metres a second, and the hardest kicks measured reach 35 ([Kellis and Katis 2007](https://pmc.ncbi.nlm.nih.gov/articles/PMC3786235), read on 2026-12-24). Anzer and Bauer report 93% for completed and 72% for failed passes, from the first 0.4 seconds of the ball's path and everybody's movement ([doi:10.1007/s10618-021-00810-3](https://doi.org/10.1007/s10618-021-00810-3), abstract read on 2026-12-24).

## 5. What Would Prove It Wrong

Both checks use labelled positions from eight matches, 0.6 seconds before the question. Each match was judged by what was learned from the other seven.

**Could a readable score replace the network? No.** The same 13,094 questions for both. Neither is told whether the ball is still on its way or just arriving, because a live system cannot know that:

| Who Gets the Ball | Right Receiver | Right One in the Top Three |
|---|---|---|
| Nearest open teammate | 24.0% | 63.9% |
| A readable score with 43 numbers for each teammate | 43.3% | 77.1% |
| The network, with the design of the one that ships | 45.2% | 78.5% |

The network wins by 1.9 points (1.0 to 2.8), in 7 of 8 matches. The page works on film, and there it wins by 2.6 (0.9 to 4.3), in 6 of 8, on 3,590 questions. On the same 3,590 from labels it wins by 3.2 (1.7 to 4.6). Its surprise is lower in all eight matches each time. So it keeps this column. Its lead comes from the questions one second before the ball arrives and while the player keeps it. Just as the ball arrives, the two are right equally often. Giving it the readable numbers on top changed nothing when it was tried, and neither did telling it who the ball came from. Those numbers are there for people. They do not explain the network's score, but they show when it is odd. Time and room say most: without them, the readable score finds the receiver 9 points less often.

**Can the options tell whether a pass arrives? Yes.** On 7,793 passes in open play, of which 84% arrive:

| What the Guess Is Made From | Less Surprise Than the Average | One That Arrives and One That Does Not: Told Apart |
|---|---|---|
| Distance to each teammate | 0.7% | 56% |
| The passer's own place and the opponents near them | 4.7% | 66% |
| Distance, time to spare and room for each teammate | 6.4% | 68% |
| All of these | 8.7% | 71% |

A coin gets 50% in the last column. The chances mean what they say: when it says 61% the pass arrives in 62%, and when it says 97%, in 95%.

**Does it hold on film, when the film stops?** The checks above use labelled positions. These use what the live system saw 0.6 seconds before 2,198 passes in open play, from the same eight matches:

| Question | Answer |
|---|---|
| Is the network good at this moment? | Of 1,708 passes that arrived it names the receiver first for 54%, and among its first three for 87%. A readable score gets 53% and 86%, so on all of them the network is not clearly ahead: +1.3 points (−1.7 to 4.4). With the ball at the passer's feet it is, by 3.2 (1.1 to 5.3) |
| Does the chance that a pass arrives hold? | Yes. It has 7.0% less surprise than the average (5.6 to 8.4). From labels it is 8.6% on the same passes |
| Are the seconds to spare right? | They are typically 0.05 s from those on labels. Open turns into closed, or the reverse, for 5% of teammates |
| Does the passer's own record help? | From labels yes, by 1.2% (0.1 to 2.3). On film it is not shown: 0.7% (−0.9 to 2.3), in 4 of 8 matches |
| Is anybody missing? | Often. Everybody is found in only 8% of these moments, and in 27% a teammate within 20 m of the passer is missing |

**Does the chance hold for one teammate, not only for the pass as a whole?** It looks like it. The ball's path names one teammate, also when the pass fails. For that teammate the chance has 12.6% less surprise than the average (9.6 to 15.6), and 7.3% less than the passer's own situation alone gives (4.7 to 9.8), in all 8 matches, on 1,789 passes. The weak spot is that nobody knows how often the path is right when a pass fails. Wrong names would not explain the result by themselves: they would give failed passes a mean chance of 79.7%, and it is 72.5%. They may explain part of it.

It would count against the idea if:

- the ball's path turns out to name the wrong teammate for most failed passes, because the result above rests on it;
- people who see the numbers beside the film often find the time to spare wrong.

## 6. What Could Fool Us

- **Guessing well is not judging well.** What a spot is worth hardly helps to guess what a player does. It is there to say whether the choice was good, and only people can check that.
- **Hard options look better than they are.** One pass in six fails. An option nobody dares to try is never seen failing. The network gives 38% of teammates a score under 2%, and together they receive 2% of the passes, yet the chance comes out at 83% for them. The page shows such chances in grey.
- **Receivers move before the ball does.** Part of the answer is in their run. That is fair as long as only what was known 0.6 seconds before is used.
- **Shots are rare.** Only 3% of moments on the ball are followed by one within 15 seconds, so "worth" is rough.
- **Labelled positions are off** by up to several metres near the corners.

## The Page

`eval/options_page.py` stops the film 0.6 seconds before a pass and puts the list beside it: the network's score, the seconds to spare, the chance that the pass arrives for an average player, and the same for this player. If the numbers look wrong to somebody who knows football, that is cheaper to find out there than in a score.

```bash
python -m eval.options_page make      # draws the films; --force to draw new ones, which moves the old ones and their answers aside
python -m eval.options_page serve     # opens on http://127.0.0.1:8798
python -m eval.options_page results   # counts the answers
```

It needs the dataset's film and labels. The networks it asks are taught without the match in question, the first time they are needed. The chances come from `training/arrive.py`. Names, teams and goalkeepers are oracle IDs from the match record.

One person judges 24 films. The bars were set before anybody had seen them:

| Question | Good | Counts Against It |
|---|---|---|
| Is the time to spare right? Twelve passes drawn at random, with one teammate said to be open and one said to be closed | Right in at least 8 of 10 that they could tell | Right in fewer than 6 of 10 |
| Who was a failed pass meant for? Twelve passes that did not arrive | The ball's path names the same teammate in at least 6 of 10 that they could tell | In fewer than half |

- **A failed pass can also have been meant for a player who is missing from the list, or for nobody.** Both answers count as a miss of the path, because it always names somebody on the list. They are also counted on their own, so that a lost player is not mistaken for a wrong path.
- **For failed passes the list stays hidden until the answer is given,** so that it cannot sway anybody.
- **The films are not quite any pass.** Those for the time to spare come from the 77% of passes with one teammate clearly open and one clearly closed among those with a score of at least 5%. Failed passes come from the 205 of 325 whose path can be read. After 94 of the others the live ball was further away than a ball can fly, after 22 it had hardly moved, and 4 times the ball or the passer was lost.
- **In 28% of these moments the ball is still on its way to the passer,** and before failed passes in 39%. The answers are split by that, because it may be where the misses gather.
