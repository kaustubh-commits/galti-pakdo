# Galti Pakdo: find the line where your thinking broke

**A maths tutor for Class 10 students that reads a photo of their notebook, puts a red box on the exact line where
the working first went wrong, and coaches them in English, Hinglish or Hindi to fix it themselves, without ever
giving away the answer.**

**Demo video (5 min):** [https://youtu.be/8mebdtzoy2c](https://youtu.be/8mebdtzoy2c)

![The red box on the student's own notebook, with the tutor's first question underneath](docs/red_box.png)

*Aman divided both sides of 2x² = 6x by x and lost the root x = 0. The red box is on his own page, line 2. The tutor
confirms line 1 was correct and asks one question about line 2. It doesn't print a solution.*

---

## Run it

**Demo mode, no API key needed.** The two demo students replay from saved model responses in `cache/`.

```bash
git clone https://github.com/kaustubh-commits/galti-pakdo.git
cd galti-pakdo
python3 -m venv .venv && source .venv/bin/activate      # Python 3.13 (3.11+ should work)
pip install -r requirements.txt
DEMO_MODE=1 streamlit run app.py
```

Open http://localhost:8501, choose a sample page (`riya_ap.jpg` or `aman_quadratic.jpg`) and press **Read my work**.

- **Works offline:** everything SymPy decides. That covers reading the page, the red box, self-locating the
  line, typing a fix and the final answer, the graph, the roadmap, the bonus question and the session log.
- **Needs a key:** free-text chat replies ("samajh nahi aaya") and new photos. In demo mode these show a short
  "not cached" message instead.

**Live mode, with your own photos.** Get a free Gemini key from [Google AI Studio](https://aistudio.google.com), then:

```bash
cp .env.example .env        # paste the key after GEMINI_API_KEY=
streamlit run app.py
```

**Tests:** run `pytest` (126 tests, offline, no key). This includes the real app driven through every self-locate
path for both demo students, all the way to a SymPy-verified answer and the end of the session.

---

## How it works

The split I settled on: the model reads the page and does the talking, and code makes every judgement
(which line is wrong, whether a fix is right, whether a reply leaks the answer).

```
photo ─▶ transcribe ─▶ student confirms ─▶ SymPy finds the first wrong line ─▶ student self-locates
                                                                                   │
        Meri Copy ◀─ saved ◀─ bonus / explain-back ◀─ recap ◀─ solved ◀─ hint ladder + graph
```

1. **Transcribe** (`tutor/pipeline.py`). Gemini copies the page *exactly, mistakes included*: every line, plus a
   machine-readable form. Bounding boxes are then snapped onto the real ink with pixel analysis
   (`tutor/layout.py`). The model decides *which* line is which; the pixels decide *where* it is. On the Riya
   sample the model's boxes were 16 to 49 px off, with lines about 54 px apart, so the red box landed on the
   wrong line until I added this.
2. **Confirm.** The student sees what was read and fixes anything misread, *before* anything is judged.
3. **Verify** (`tutor/verify.py`). SymPy checks every line. A correct step keeps the answer set of the original
   problem. The first line whose answer set changes (a root lost, a wrong value added) is where the thinking broke.
   The LLM writes the hints but may only move the blame *earlier*, onto a line SymPy couldn't read. It can never
   blame a line SymPy proved correct.
4. **Self-locate ("Pehle khud pakdo").** Before any hint, the student taps the line they suspect. That one tap
   sets how much help they get:
   - the right line → light touch;
   - an earlier line → they're told that line *is* correct, so their trust in good work is protected;
   - a later line or "No idea" → hints start one level deeper.
5. **Hint ladder.** Five levels: point at the line → test with a number → the idea → a simpler problem → a worked
   example with different numbers. Wrong fixes and "samajh nahi aaya" ("didn't understand") move the student down
   a level. Finding a lost root counts as *progress*, not a mistake. Every model-written hint and reply passes a
   **leak guard**, which blocks the final value, a lost root, or any equation whose solutions *are* the answer.
6. **Graph se dekho** (`tutor/graphs.py`). Unlocks at hint level 2, when the student says they're confused, or on
   request. It shows the same mistake as a picture:
   - for an equation: the original and the student's line, plotted. "The original crosses zero twice, your line
     crosses once. Where did one go?"
   - for an AP: the real terms against the student's formula.
   There are no numbers on the graph until the question is solved.
7. **Ending** (`tutor/ending.py`). It always ends the same way:
   - a **recap**: where the mistake was, why it was wrong, and the right method, shown only now;
   - then **one activity**. A student who found the line themselves gets an explain-back question. Everyone else
     gets a **bonus question** with the same structure and new numbers, generated in code from templates and
     checked by SymPy;
   - then the session is **saved**, and the student moves to the next question.
8. **Meri Copy.** Each student's log: question, mistake, line, hints used, whether they found and fixed it
   themselves, their own explanation, and hints per question over time.

Also included:
- **Kahan se aaya, kahan jayega** ("where it came from, where it leads"): a map of NCERT chapters showing which
  Class 9 topic the mistake comes from and which JEE or Commerce topics in Class 11–12 it leads to.
- **Read aloud** (gTTS).
- **A teacher view** that shows every decision.

![The end of a session: recap, bonus question, saved](docs/ending.png)

---

## Design decisions, and the research behind them

Each row is a problem I ran into or read about, and what I did about it.

| Decision | Why |
|---|---|
| **SymPy finds the wrong line; the LLM only explains it** | LLMs are much better at *correcting* a reasoning error once told where it is than at *finding* it ([Tyen et al., 2024](https://aclanthology.org/2024.findings-acl.826/), *LLMs cannot find reasoning errors, but can correct them given the error location*). ProcessBench ([Zheng et al., ACL 2025](https://arxiv.org/abs/2412.06559)) shows that identifying the *earliest* wrong step in maths solutions is hard even for strong models. Wrongly blaming a correct line is worse than not helping, so a symbolic checker makes that call |
| **Verify first, then generate the hint** | *Stepwise Verification and Remediation of Student Reasoning Errors with LLM Tutors* ([Daheim et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.478/)) shows that tutor replies grounded in an explicit verification of the student's solution are more targeted and hallucinate less than replies generated directly. Here the verification is SymPy's, and it is passed to every prompt |
| **Diagnose the mistake type, then choose a teaching move** | Bridge ([Wang et al., NAACL 2024](https://aclanthology.org/2024.naacl-long.120/)) models how expert teachers remediate maths mistakes: identify the error, pick a strategy, then respond. LLM replies improve when given these decisions. That's the misconception label plus the five-level ladder |
| **Never reveal the answer; scaffold instead** | MathDial ([Macina et al., Findings of EMNLP 2023](https://aclanthology.org/2023.findings-emnlp.372/)) found that LLM tutors tend to tell the solution too early. MRBench ([Maurya et al., NAACL 2025](https://aclanthology.org/2025.naacl-long.57/)) evaluates tutors on mistake identification, mistake location, *not revealing the answer*, guidance and actionability. These are the exact dimensions behind the leak guard, the self-locate step and the hint ladder |
| **Copy the mistakes, and let the student confirm the reading** | FERMAT ([Nath et al., ACL 2025](https://aclanthology.org/2025.acl-long.720/)) shows that vision-language models struggle to detect and localise errors in *handwritten* maths. PINK ([Seong et al., 2026](https://arxiv.org/abs/2604.22774)) names the failure mode directly: VLMs *over-correct*, "fixing" a student's mistakes while transcribing. A tutor that silently fixes the page has nothing left to find, hence a transcription prompt that forbids fixing and a confirm step before anything is judged |
| **The student finds the line first** | Self-explanation and error detection are themselves learning. The tap is also the cheapest adaptation signal there is (no model call), and it decides how deep the help starts |
| **A bonus question from templates, not from the LLM** | The answer key must be right. Templates give new numbers with a SymPy-checked answer, and a fixed seed, so a demo replay is identical |

---

## Limitations

What it doesn't do yet, and where it can go wrong:

- **Coverage.** The checker handles equations and expressions in one unknown, plus arithmetic progressions
  (through the given values a, d and n). Proofs, geometry and constructions aren't checked line by line. Without a
  provable wrong line, the tutor doesn't put up a red box; it asks the student to compare two lines.
- **Unverified references.** For word problems such as an AP, the reference answer comes from the model and is
  marked as *not symbolically verified* in the teacher view.
- **Reading handwriting.** Messy handwriting, multi-column pages or crossed-out work can still be misread. The
  confirm step catches most of this, but it relies on the student checking.
- **Box snapping** is tuned for ruled notebook pages. When the ink bands don't match the lines, it falls back to
  the model's own boxes and says so in the teacher view.
- **Language.** Hindi and Hinglish interface text is written by hand. Model hints follow the chosen language. The
  misconception label is in English.
- **Demo mode** replays cached responses, so free-text chat only works with a key.
- **Memory** is a local JSON file (`data/memory.json`). There's no login and no sync across devices.

## Future work

- More templates: linear equations, pairs of linear equations, trigonometric identities, surds.
- Spaced practice from Meri Copy: bring back a trap the student fell into a week later, as a new bonus question.
- On-device OCR for low-bandwidth phones, with the model only for the hints.
- A teacher dashboard across a class: which misconceptions are common this week.
- Proper Hindi script on the red-box label (the current image font has no Devanagari).

---

## Project layout

```
app.py                 Streamlit app: stages, layout, the one CSS block, copy in 3 languages
tutor/pipeline.py      transcribe → solve → diagnose → tutor_turn; hint ladder; leak guard; self-locate
tutor/verify.py        SymPy line checker (answer sets), fix judging, final-answer detection
tutor/layout.py        snaps line boxes onto the real ink (ruled lines, margin and page edges ignored)
tutor/graphs.py        "Graph se dekho" (Altair), with the leak guard while unsolved
tutor/ending.py        recap, explain-back vs bonus, bonus templates checked by SymPy
tutor/roadmap.py       NCERT chapter map (data/roadmap.json): gap source and what it unlocks
tutor/media.py         red box drawing, voice (gTTS), Meri Copy memory
tutor/llm.py           Gemini / OpenAI / Anthropic wrapper with an on-disk cache and DEMO_MODE
.streamlit/config.toml the notebook theme
tests/                 126 offline tests
```

## Credits

Built on open-source libraries:
- [Streamlit](https://streamlit.io) (UI)
- [SymPy](https://www.sympy.org) (symbolic checking)
- [Pillow](https://python-pillow.org) and [NumPy](https://numpy.org) (images and ink detection)
- [pandas](https://pandas.pydata.org)
- [Altair](https://altair-viz.github.io) (graphs)
- [python-dotenv](https://github.com/theskumar/python-dotenv)
- [gTTS](https://github.com/pndurette/gTTS) (voice)
- [google-genai](https://github.com/googleapis/python-genai), with **Google Gemini** as the vision and tutoring model

Type: [Mukta](https://fonts.google.com/specimen/Mukta) (Ek Type) and
[JetBrains Mono](https://www.jetbrains.com/lp/mono/), both under the SIL Open Font License.

UI pass guided by [unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky (heydamir/unslop,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
