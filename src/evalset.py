"""Evaluation protocol: which sentences and which reference clips are used
where.

The hidden scorer uses sentences we have never seen and held-out recordings
of the target. We mirror that split locally so our reported numbers mean
something:

  FIT sentences  -> inside the fitness function during search
  VAL sentences  -> never inside fitness; model selection and reporting only
  FIT clips (5)  -> the target embedding the search optimizes toward
  VAL clips (3)  -> held-out target recordings; the honest similarity number

Sentence lengths are deliberately spread. Kokoro indexes the style tensor
by phoneme count (`pack[len(ps)-1]`), so a sentence set clustered at one
length would only ever test a handful of the 510 rows.
"""
import glob
import os

import paths

# Short / medium / long / question — spread across tensor rows.
FIT = [
    "Sure, let me check that for you right away.",
    "Your appointment is confirmed for Thursday at four fifteen in the afternoon.",
    "I understand how frustrating that must be, and I want to get it sorted out today, "
    "so let me pull up the details on my end and walk you through exactly what happened.",
    "Could you tell me which number you are calling from?",
]

# Held out from every fitness call. Style-matched to the reference material
# (support calls, everyday speech) but no overlap with the reference
# transcripts or with FIT.
VAL = [
    "Thanks for holding, I appreciate your patience.",
    "The payment went through, and you should see the receipt in your inbox shortly.",
    "Can you check whether the light on the front panel is blinking or steady?",
    "We had a lot of rain last week, so the roads were completely flooded.",
    "I will note that on your account and follow up on Monday morning.",
    "Honestly, I would go with the second option if it were up to me.",
    "Please hold on for just a moment while I transfer you to the right department, "
    "and if the call drops for any reason, we will call you straight back.",
    "That comes to three hundred and sixty two rupees including tax.",
    "Are you seeing the same error when you try it on your phone?",
    "It took me a while to get used to living here, but now I would not move anywhere else.",
]

# Deterministic, interleaved so neither half is all-one-recording-session.
FIT_CLIPS = ["01.wav", "03.wav", "04.wav", "06.wav", "08.wav"]
VAL_CLIPS = ["02.wav", "05.wav", "07.wav"]


def clip_paths(which):
    names = {"fit": FIT_CLIPS, "val": VAL_CLIPS,
             "all": FIT_CLIPS + VAL_CLIPS}[which]
    return [os.path.join(paths.REFERENCE, n) for n in sorted(names)]


def all_clips():
    return sorted(glob.glob(os.path.join(paths.REFERENCE, "*.wav")))
