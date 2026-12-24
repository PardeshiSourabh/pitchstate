# Score Every Option

A proposal, 2026-12-24. Part of [How Pitchstate Should Learn](learning-design.md). The cheap checks are done: one changed the plan, the other passed. Not built.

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

The labels never say who a failed pass was meant for, only which of 18 zones of the pitch it ended in. In the check below every teammate therefore stays possible for a failed pass, each as much as they were likely to be picked. The recording can do better, because the ball's path as it leaves the foot points at somebody. On the half recorded so far, a rule with two numbers and no training, the angle to that path and the distance, picks the labelled receiver for 80% of 318 completed passes. Anzer and Bauer report 93% for completed and 72% for failed passes, from the first 0.4 seconds of the ball's path and everybody's movement ([doi:10.1007/s10618-021-00810-3](https://doi.org/10.1007/s10618-021-00810-3), abstract read on 2026-12-24).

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

It would count against the idea if:

- once the ball's path says who each failed pass was meant for, the options no longer beat the passer's own situation;
- people who see the numbers beside the film often find the time to spare or the intended receiver wrong.

## 6. What Could Fool Us

- **Guessing well is not judging well.** What a spot is worth hardly helps to guess what a player does. It is there to say whether the choice was good, and only people can check that.
- **Hard options look better than they are.** One pass in six fails. An option nobody dares to try is never seen failing.
- **Receivers move before the ball does.** Part of the answer is in their run. That is fair as long as only what was known 0.6 seconds before is used.
- **Shots are rare.** Only 3% of moments on the ball are followed by one within 15 seconds, so "worth" is rough.
- **Labelled positions are off** by up to several metres near the corners.

## The Smallest Useful Version

A page with the film stopped at a decision and the list of options beside it: the network's score, the seconds to spare, the chance that the pass arrives for an average player, and the same for this player. If the numbers look wrong to somebody who knows football, that is cheaper to find out there than in a score.
