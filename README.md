# 🔍 Galti Pakdo: find where your thinking broke

An AI maths tutor for Class 10 students (Seekho AI Intern, Stage 1). A student uploads **one phone photo**
of a question and their handwritten attempt. Galti Pakdo:

1. **reads the attempt exactly as written**, mistakes included, and the student confirms the reading;
2. **puts a red box on the exact line** where the working first went wrong, checked with SymPy rather than guessed;
3. **guides the student to fix that line themselves**, in English, Hinglish or Hindi, and never gives the answer;
4. **stays with them until they reach the correct final answer**, adapting how much help it gives.

> 📹 Demo video: *coming soon*  ·  🌐 Live demo: *coming soon*

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add a free Gemini key from https://aistudio.google.com
streamlit run app.py
```

**No key?** Run `DEMO_MODE=1 streamlit run app.py`. The demo samples replay from `cache/`, the saved model
responses, so nothing calls an API.

**Tests** (offline, no key needed): `pytest`

## How it works (short version)

| Step | Who decides | Why |
|---|---|---|
| Read the photo | Vision LLM (Gemini), told to copy mistakes, never fix them | Vision models quietly "auto-correct" handwriting, so the student confirms the reading |
| Where each line is | Pixels (`tutor/layout.py`) | The model knows *which* line is which, but its boxes drift; we snap them to the real ink |
| Which line is wrong | **SymPy** (`tutor/verify.py`) | A correct step keeps the same answer set. The first line whose answers change is where thinking broke. The LLM may only move the blame *earlier*, onto a line SymPy couldn't read |
| How to help | LLM hint ladder (5 levels) + leak guard | Hints go deeper only when the student shows they're stuck; anything that would reveal the answer is blocked |
| Is the fix right? | **SymPy** | Every typed attempt is checked symbolically before anyone praises it |
| Find it yourself first | The student | Before any hint, the student taps the line they suspect. That tap sets how deep the help starts |
| Kahan se aaya, kahan jayega | Keyword rules over `data/roadmap.json` | Shows which Class 9 chapter the mistake comes from, and which JEE or Commerce topics in Class 11–12 the idea unlocks. No API call |

## Credits

Built on open-source libraries: [Streamlit](https://streamlit.io) (UI), [SymPy](https://www.sympy.org) (symbolic
checking), [Pillow](https://python-pillow.org) and [NumPy](https://numpy.org) (image handling and ink detection),
[pandas](https://pandas.pydata.org), [python-dotenv](https://github.com/theskumar/python-dotenv),
[gTTS](https://github.com/pndurette/gTTS) (voice), and [google-genai](https://github.com/googleapis/python-genai)
with Google Gemini as the vision and tutoring model. Type: [Mukta](https://fonts.google.com/specimen/Mukta) (Ek
Type) and [JetBrains Mono](https://www.jetbrains.com/lp/mono/), both under the SIL Open Font License. AI coding
assistance: Claude Code.

UI pass guided by [unslop](https://github.com/heydamir/unslop) by Damir Sokolovsky (heydamir/unslop,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
