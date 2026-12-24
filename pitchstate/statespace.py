"""The state space: every signal we want to know about a match, and what must be recorded to work it out.

Three layers. The recording (capture.py) is made once from the video. Signals are calculated from it and can be
recalculated at any time. Profiles gather signals about one person over many matches. Predictions read all three.
A signal whose needs are not recorded fails the tests, so a gap is found before matches are processed, not after.

state: built   calculated today, live
       after   calculated afterwards from a recording (bodies.py, touches.py, spells.py); docs/capture.md says how well
       ready   everything it needs is recorded, the calculation is not written
       person  comes from the match sheet, because video cannot show it
"""
P, B, F = "people.", "ball.", "frames."
WHERE, POSE, WHO, BALL = (P + "xy", P + "box", F + "seconds"), (P + "pose", P + "facing", P + "sure"), (P + "who", P + "colour", "sheet.lineup"), (B + "uv", B + "conf", B + "xy")
EVERY = WHERE + WHO + BALL
SIGNALS = [
 # group, signal, meaning, needs, state
 ("Player Now", "Position and speed", "Where each player is and how they are moving", WHERE + WHO, "built"),
 ("Player Now", "Change of movement", "Starting, stopping or turning, over the last seconds", WHERE + WHO, "ready"),
 ("Player Now", "Body shape", "Shoulders, hips and feet: open, closed, or half turned", POSE, "ready"),
 ("Player Now", "Looking around", "Head turns before the ball comes; only where the head is large enough to read", POSE, "ready"),
 ("Player Now", "Asking for the ball", "A raised or pointing arm", POSE, "ready"),
 ("Player Now", "Running load", "Distance and sprints, in the last minute and so far today", WHERE + WHO, "ready"),
 ("Ball Reception", "Speed and angle of arrival", "How hard the ball comes and from which side of the body", EVERY + POSE, "after"),
 ("Ball Reception", "Underhit or overhit", "Whether the receiver must hurry, wait, stretch or come back for it", EVERY + POSE, "after"),
 ("Ball Reception", "Height and bounce", "On the ground, bouncing or in the air; estimated from one camera", BALL + (F + "seconds",), "after"),
 ("Ball Reception", "First touch", "Which foot, how far the ball runs, and towards or away from pressure", EVERY + POSE, "after"),
 ("On the Ball", "Touches and time", "Number of touches and seconds on the ball", EVERY + POSE, "after"),
 ("On the Ball", "Foot used", "Left or right foot for each touch and pass", BALL + POSE + WHO, "after"),
 ("On the Ball", "Time available", "Seconds before the nearest opponents can arrive, and from which side", EVERY + POSE, "built"),
 ("On the Ball", "Passing options", "Every teammate: lane, space, movement, and whether being closed down", EVERY + POSE, "built"),
 ("On the Ball", "What was chosen", "Who the ball was meant for, how it was played, and separately whether it arrived", EVERY + POSE, "ready"),
 ("Team Now", "State of play", "Building up, recycling, attacking, quick break, defending deep, restart; as chances, not one fixed label", EVERY, "ready"),
 ("Team Now", "Momentum", "Territory, possession and chances over the last minutes", EVERY, "ready"),
 ("Team Now", "Pressing as a unit", "How many press, how close together in time, and what sets them off", EVERY, "ready"),
 ("Team Now", "Shape", "Lines, width, depth and gaps, with and without the ball", WHERE + WHO, "ready"),
 ("Team Now", "Off-ball runs", "Runs behind, dropping to receive, and pulling a marker away", EVERY, "ready"),
 ("Match", "Clock and score", "Time left and who is ahead", (F + "seconds", "sheet.halves", "sheet.notes"), "person"),
 ("Match", "What each side needs", "Who gains from a draw, table position, two-leg score", ("sheet.competition", "sheet.season", "sheet.notes"), "person"),
 ("Match", "Substitutions", "Who came on, when, and for whom", ("sheet.substitutions",), "person"),
 ("Match", "Conditions", "Surface and weather", ("sheet.surface", "sheet.weather"), "person"),
 ("Player Profile", "Same person across matches", "One private code per person, so history adds up", ("sheet.lineup", "sheet.kick_off"), "person"),
 ("Player Profile", "Under pressure", "What the player does, and how often it works, as time runs out", EVERY + POSE, "ready"),
 ("Player Profile", "Weaker foot and weaker side", "How often each foot is used, and how well", BALL + POSE + WHO, "ready"),
 ("Player Profile", "Range of passing", "Accuracy by distance, height and foot", EVERY + POSE, "ready"),
 ("Player Profile", "Control", "Distance the first touch runs, by speed and height of the pass", EVERY + POSE, "ready"),
 ("Player Profile", "Role in attacks", "Starts attacks, links them, or finishes them", EVERY, "ready"),
 ("Player Profile", "Partners", "Who they look for, compared with who was available", EVERY, "ready"),
 ("Team Profile", "Pressing habits", "What usually triggers the press, and how fast it closes", EVERY, "ready"),
 ("Team Profile", "Ways of attacking", "Sequences the team repeats", EVERY, "ready"),
]
def recorded():
    from .capture import SHEET, TABLES
    return {f"{t}.{n}" for t, c in TABLES.items() for n, _, _ in c} | {f"sheet.{k}" for k in SHEET}
def missing(): r = recorded(); return {s[1]: [n for n in s[3] if n not in r] for s in SIGNALS if any(n not in r for n in s[3])}
def page():
    say = dict(built="Calculated live", after="Calculated from a recording", ready="Recorded, not yet calculated", person="From the match sheet"); o = ["# State Space", "", "Every signal Pitchstate aims to know about a match. The recording is made once from the video; each signal is calculated from it, so a new one needs a new calculation and not the video.", "", "Generated by `python -m pitchstate.statespace`. Tests fail if a signal needs something that is not recorded.", "",
        "\"Recorded\" means the measurements it depends on are saved. It does not mean the signal is accurate: each one still has to be checked against real play before anything relies on it. How well those calculated from a recording do is in [Recording a Match](capture.md).", ""]
    for g in dict.fromkeys(s[0] for s in SIGNALS): o += [f"## {g}", "", "| Signal | Meaning | Status |", "|---|---|---|"] + [f"| {n} | {m} | {say[st]} |" for a, n, m, _, st in SIGNALS if a == g] + [""]
    return "\n".join(o + ["## What a Recording Cannot Recover", "", "- Anything outside the picture, hidden behind other players, or too small to see.", "- Fine detail no network was asked for, such as finger or eye movement. That would need the video again, which is why each recording keeps the video's fingerprint.", "- Instructions, intentions and strength. These can only be inferred from behaviour over many matches.", ""])
if __name__ == "__main__": open("docs/state-space.md", "w").write(page()); print(len(SIGNALS), "signals, missing:", missing())
