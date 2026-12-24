# Start From the Average

A proposal, 2026-12-24. Part of [How Pitchstate Should Learn](learning-design.md). The cheap check is done and passed. Not built.

## 1. The Football Reason

Two players in the same spot do not do the same thing, and do not do it equally well: the weaker foot, the range of their passing, their calm when somebody closes in. A scout who has never seen a player assumes they are like others in that position, and changes their mind play by play. Quickly at first, more slowly later.

## 2. The Situation

Every play by a player whose name is known. In open play a player makes about 21 passes in a match (half of them make between 11 and 35), so most profiles will rest on little.

## 3. What It Adds

Who the player is. No position or speed contains that.

## 4. How to Measure It

For each habit, first ask what an average player in that position would have done in the same situation: same place, same opponents nearby, same teammates ahead. Then move the player's own number towards what they did. How far it moves depends on three things that are learned, not chosen:

- **How much people differ in this habit at all.** If hardly, one play means little.
- **How much is known already.** The first plays move the number most.
- **How sure the recording is** about what happened, who it was and which foot. A play read with 60% confidence should count for less than one that is certain.

An example. The average pass in open play arrives 84% of the time. For a player never seen before, one failed pass moves their own chance from 84% to 82%, and one that arrives moves it to 84.4%. After 36 passes, half of what is believed about them is their own record and half is still the average.

The first version is a line of arithmetic for each habit (statisticians call it partial pooling). It has a useful side effect. Evidence from different matches simply adds up, so people can add to a profile by sharing a small table of plays, without any video. A network that reads a player's plays and writes the numbers would replace it only if it guesses hidden matches better.

## 5. What Would Prove It Wrong

The check used 7,807 passes by 201 players, 57 of them in more than one match. Each match was judged with everything learned from the other seven. "Surprise" is how unlikely a method thought the thing that really happened was; less is better.

**Is the learned rule better than the obvious ones?** Compared with the average for the position and the situation, for whether a pass arrives:

| Guess Made From | After 1 to 14 Earlier Passes | After 15 to 39 | After 40 or More |
|---|---|---|---|
| The player's own percentage so far | 11.4% more surprise | 1.5% more | 3.6% more |
| The average, moved by the learned amount | 0.6% less | 2.6% less | 0.8% less |

The other habits look alike. A player's own percentage guesses clearly worse than the average for four of the six, and no better for the other two. The learned amount does better than the average for all six, by 0.8 to 2.9%. For four of them that is clear when whole matches are compared: playing it forward, passing quickly, whether a pass arrives, and whether it arrives under pressure. For the two about long passes it could still be chance. So the plain percentages found in match statistics say less about a player's next play than the average of their position does.

**Do players really differ?**

| Habit | Average | Two Players in Three Are Between | Half Known After | Less Surprise From Other Matches Alone, and in How Many Matches |
|---|---|---|---|---|
| Plays it forward | 42% | 34% and 51% | 35 passes | 0.6% (−0.1 to 1.4%), 6 of 8 |
| Plays it long | 11% | 8% and 15% | 89 passes | 0.7% (−0.6 to 2.0%), 4 of 8 |
| Passes within 1.5 s of getting the ball | 58% | 50% and 66% | 36 passes | 0.0% (−0.7 to 0.8%), 6 of 8 |
| The pass arrives | 84% | 77% and 89% | 36 passes | 1.4% (−0.1 to 2.8%), 6 of 8 |
| It arrives with an opponent within 3 m | 79% | 70% and 86% | 26 passes | 1.2% (−0.8 to 3.3%), 4 of 8 |
| It arrives when played long | 56% | 42% and 69% | 13 long passes | 2.7% (−2.9 to 8.3%), 4 of 6 |

"Between" already allows for position, place on the pitch and the opponents nearby. Handing the same passes to random players in the same position and match gives spreads about a third as wide, so these are real differences.

**Does it still help on top of the best guess there is?** The checks above start from a rough picture of the situation. Here the player's own record is added to the best guess available, learned as the matches go on:

| Question | The Best Guess So Far | With the Player's Own Record | With Another Player's Record |
|---|---|---|---|
| Who gets the ball, asked as it arrives | A network with the design of the one that ships | 0.5% less surprise (−0.3 to 1.3%) | No change |
| Who gets the ball, asked while they keep it | The same | 0.9% less (0.4 to 1.4%) | No change |
| Does the pass arrive? | [The options](score-every-option.md) | 1.2% less (0.0 to 2.5%) | 0.7% more |

What the checks taught:

- **It is about the person, and it is small.** Somebody else's record does not help, so the gain is real. But even a perfect profile would take only about 2 to 6% off the surprise for one of these habits, because most of what happens to a single pass is not down to who plays it. Profiles are worth having for what they say about a player. They will not transform the prediction by themselves.
- **A step for the team is not shown yet.** The rest of the team's record on the day takes 1.0% off the surprise about whether a pass arrives, but only in 4 of 8 matches (−0.8 to 2.9%). The player's own record helps beyond it, by 0.6% in 7 of 8 (0.3 to 1.0%). So the way from everybody to the person can pass through the team, but how far to move for the team has to be learned as well, and it may come out as nothing.
- **Skill may carry over better than choice.** Whether passes arrive comes closest to helping in another match. How quickly a player releases the ball does not carry over at all. But none of the six is certain when whole matches are compared, and arriving under pressure helped in only 4 of 8. So how much to carry over has to be learned for each habit, not assumed from this split.
- **Partners matter.** A good part of the gain in guessing the receiver comes from who a player has tended to pass to.

It would count against the idea if the gain did not grow with more matches for each player, or if the learned amount stopped beating the average for any of the six.

## 6. What Could Fool Us

- **The job, not the person.** Of the 57 players seen in more than one match, 27 were listed in more than one position. The average has to follow the position, and only the difference belongs to the player.
- **The plan of the day.** What is learned during a match may be the coach's plan or the opponent.
- **Wrong names.** From video, names are right 76 to 83% of the time on a familiar camera. A wrong name puts somebody else's play into a profile.
- **The weaker foot is untested.** The labels name the foot for shots only. The recording gives one for every touch; see [Recording a Match](../capture.md) for how well.
