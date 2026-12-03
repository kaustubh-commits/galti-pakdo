"""Galti Pakdo - an AI maths tutor that points at the line where your thinking broke.

Run:  streamlit run app.py

Look: a school notebook. Paper, graphite, blue ball-pen ink for every control, and the
teacher's red pen kept only for marking mistakes. Theme in .streamlit/config.toml, all
styling in the one CSS block below. UI pass guided by unslop (heydamir/unslop, CC BY 4.0).
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from tutor import ending, graphs, llm, pipeline, roadmap, verify
from tutor.media import draw_boxes, load_memory, load_photo, remember, speak

st.set_page_config(page_title="Galti Pakdo · Seekho maths tutor", page_icon=":material/ink_pen:", layout="wide")
SAMPLES = Path(__file__).parent / "samples"

# ---------------------------------------------------------------- copy, in the student's language
UI = {
    "English": {
        "step_title": 'Your next step', "step_fix": 'Rewrite line {n} correctly. Type the whole line, e.g. {tpl}', "step_final": 'Now write your final answer, e.g. {tpl}', "step_bonus": 'Solve the bonus question: type {tpl}', "step_learned": 'Type one line about what you learned', "qr_confused": "I don't get it", "qr_hint": 'Give me a hint', "qr_graph": 'Show the graph', "lang_note": 'Language will apply from the next question.', "lang_pick": 'First, choose your language', "sorry_read": "I couldn't read this page right now. Try one of the sample pages, or check your internet and try again.", "sorry_check": "I couldn't check your work right now. Please try again in a moment.", "sorry_reply": "I couldn't answer just now. Try again in a moment, or tap Give me a hint.", "tech": 'Technical details (for the teacher)',
        "chat_bonus": "Your answer to the bonus question", "chat_learned": "What did you learn, in your own words", "bonus_res": {"right": "bonus right", "right after hint": "bonus right after a hint", "saw the method": "bonus: saw the method"},
        "hint": "hint",
        "nav": ["Tutor", "Meri Copy"],
        "graph_title": "Graph se dekho", "graph_btn": "Show graph",
        "copy_title": "Meri Copy", "copy_sub": "Every question you finished, and how much help it took",
        "copy_empty": "Nothing here yet. Finish a question and it shows up in your copy.",
        "copy_chart": "Hints per question", "copy_trend": "Fewer hints over time means the idea is sticking",
        "attempt": "Question", "found_line": "line", "self_yes": "found it yourself", "self_no": "needed the red box",
        "fixed_yes": "fixed it yourself", "fixed_no": "not fixed yet",
        "tagline": "Find the line where it went wrong, then fix it yourself",
        "name": "Your name", "language": "Language", "voice": "Read replies aloud",
        "notebook": "Your notebook", "fixed": "fixed yourself", "not_yet": "not yet", "hints": "hints",
        "map_btn": "Class 9–10 map", "new_btn": "New question",
        "steps": ["Photo", "Check the reading", "Find the galti", "Fix it"],
        "upload_title": "Show your working",
        "upload_sub": "One phone photo of the question and your handwritten attempt",
        "photo": "Photo of your notebook", "sample": "Or try a sample page",
        "how_title": "How it works",
        "how": ["I read your page exactly as you wrote it, mistakes included",
                "You point at the line you think went wrong",
                "I mark the real one in red, and you fix it yourself"],
        "read_btn": "Read my work", "reading": "Reading your handwriting exactly as written",
        "confirm_title": "Check what I read",
        "confirm_sub": "I copied your page exactly, mistakes included, so we check your thinking and not a "
                       "tidied-up copy. Fix any line I misread.",
        "question": "Question", "col_line": "Line", "col_wrote": "You wrote", "col_maths": "Maths",
        "confirm_btn": "Yes, this is what I wrote", "checking": "Solving it myself, then checking each of your lines",
        "locate_title": "Find the galti", "locate_note": "No hints yet. Finding it yourself is half the learning.",
        "line": "Line",
        "tutor_title": "Fix it yourself", "solved_title": "Solved, by you", "correct_title": "Every line is right",
        "correct_msg": "I checked each line, and none of them changes the answer.",
        "chat_fix": "Reply, ask, or type your corrected line", "chat_final": "Type your next line or the final answer",
        "chat_explain": "In one line: why did that line go wrong", "thinking": "Thinking",
        "box": "Check this line", "box_found": "You found it",
        "stamp": "Shabaash",
        "road_title": "Where this comes from, and where it leads",
        "legend": ["this chapter", "where the gap comes from", "needed before", "what it unlocks in Class 11–12"],
        "map_title": "Class 9–10 maths: what is needed for what",
        "map_toggle": "Show where it leads in Class 11–12 (JEE, Commerce)",
        "map_note": "An arrow means “is needed for”. NCERT rationalised syllabus",
    },
    "Hinglish": {
        "step_title": 'Aapka agla step', "step_fix": 'Line {n} ko sahi likho. Poori line type karo, jaise {tpl}', "step_final": 'Ab apna final answer likho, jaise {tpl}', "step_bonus": 'Bonus sawaal solve karo: {tpl} likho', "step_learned": 'Ek line mein likho kya seekha', "qr_confused": 'Samajh nahi aaya', "qr_hint": 'Hint do', "qr_graph": 'Graph dikhao', "lang_note": 'Bhasha agle sawaal se lagu hogi.', "lang_pick": 'Pehle apni bhasha chuno', "sorry_read": 'Abhi yeh page padh nahi paaya. Ek sample page try karo, ya internet check karke dobara try karo.', "sorry_check": 'Abhi aapka kaam check nahi ho paaya. Thodi der mein dobara try karo.', "sorry_reply": 'Abhi jawab nahi de paaya. Thodi der mein dobara try karo, ya Hint do dabao.', "tech": 'Technical details (teacher ke liye)',
        "chat_bonus": "Bonus sawaal ka answer likho", "chat_learned": "Kya seekha, apne shabdon mein", "bonus_res": {"right": "bonus sahi", "right after hint": "bonus hint ke baad sahi", "saw the method": "bonus: tarika dekha"},
        "hint": "hint",
        "nav": ["Tutor", "Meri Copy"],
        "graph_title": "Graph se dekho", "graph_btn": "Graph dikhao",
        "copy_title": "Meri Copy", "copy_sub": "Har sawaal jo aapne poora kiya, aur kitni help lagi",
        "copy_empty": "Abhi yahan kuch nahi hai. Ek sawaal poora karo, woh yahan aa jayega.",
        "copy_chart": "Har sawaal pe kitne hints", "copy_trend": "Hints kam hote ja rahe hain matlab baat samajh aa rahi hai",
        "attempt": "Sawaal", "found_line": "line", "self_yes": "khud pakdi", "self_no": "red box se pata chala",
        "fixed_yes": "khud theek kiya", "fixed_no": "abhi theek nahi hua",
        "tagline": "Galti wali line dhoondho, phir khud theek karo",
        "name": "Aapka naam", "language": "Bhasha", "voice": "Jawab bolkar sunao",
        "notebook": "Aapki notebook", "fixed": "khud theek kiya", "not_yet": "abhi nahi", "hints": "hints",
        "map_btn": "Class 9–10 ka map", "new_btn": "Naya sawaal",
        "steps": ["Photo", "Reading check", "Galti pakdo", "Khud sudhaaro"],
        "upload_title": "Apna kaam dikhao",
        "upload_sub": "Question aur apna likha hua hal, ek phone photo mein",
        "photo": "Notebook ki photo", "sample": "Ya ek sample page try karo",
        "how_title": "Kaise kaam karta hai",
        "how": ["Main aapka page bilkul waisa hi padhta hoon, galtiyon ke saath",
                "Aap batao kaunsi line galat lagti hai",
                "Main asli galti red mein mark karta hoon, aur theek aap khud karte ho"],
        "read_btn": "Mera kaam padho", "reading": "Aapki likhawat bilkul waisi hi padh raha hoon",
        "confirm_title": "Dekho maine kya padha",
        "confirm_sub": "Maine aapka page bilkul waisa hi copy kiya hai, galtiyon ke saath, taaki hum aapki soch "
                       "check karein. Kuch galat padha ho toh yahin theek kar do.",
        "question": "Question", "col_line": "Line", "col_wrote": "Aapne likha", "col_maths": "Maths",
        "confirm_btn": "Haan, maine yahi likha hai", "checking": "Pehle khud solve kar raha hoon, phir aapki har line check",
        "locate_title": "Galti pakdo", "locate_note": "Abhi koi hint nahi. Khud dhoondhna hi aadhi padhai hai.",
        "line": "Line",
        "tutor_title": "Ab khud sudhaaro", "solved_title": "Ho gaya, aapne khud kiya", "correct_title": "Har line sahi hai",
        "correct_msg": "Maine har line check ki, koi bhi line answer nahi badalti.",
        "chat_fix": "Jawab do, poocho, ya sahi line likho", "chat_final": "Agli line ya final answer likho",
        "chat_explain": "Ek line mein: galti kyun hui thi", "thinking": "Soch raha hoon",
        "box": "Yeh line dekho", "box_found": "Sahi pakde hain",
        "stamp": "Shabaash!",
        "road_title": "Kahan se aaya, kahan jayega",
        "legend": ["yeh chapter", "galti yahan se aati hai", "pehle zaroori", "aage Class 11–12 mein"],
        "map_title": "Class 9–10 maths: kya kiske liye zaroori hai",
        "map_toggle": "Aage Class 11–12 mein kahan kaam aata hai (JEE, Commerce)",
        "map_note": "Teer ka matlab: “iske liye zaroori hai”. NCERT rationalised syllabus",
    },
    "हिंदी": {
        "step_title": 'आपका अगला कदम', "step_fix": 'लाइन {n} को सही लिखिए। पूरी लाइन टाइप कीजिए, जैसे {tpl}', "step_final": 'अब अपना अंतिम उत्तर लिखिए, जैसे {tpl}', "step_bonus": 'बोनस प्रश्न हल कीजिए: {tpl} लिखिए', "step_learned": 'एक लाइन में लिखिए क्या सीखा', "qr_confused": 'समझ नहीं आया', "qr_hint": 'संकेत दीजिए', "qr_graph": 'ग्राफ़ दिखाइए', "lang_note": 'भाषा अगले प्रश्न से लागू होगी।', "lang_pick": 'पहले अपनी भाषा चुनिए', "sorry_read": 'अभी यह पेज पढ़ा नहीं जा सका। कोई नमूना पेज आज़माइए, या इंटरनेट जाँचकर दोबारा कोशिश कीजिए।', "sorry_check": 'अभी आपका हल जाँचा नहीं जा सका। थोड़ी देर में दोबारा कोशिश कीजिए।', "sorry_reply": 'अभी जवाब नहीं दे पाया। थोड़ी देर में दोबारा कोशिश कीजिए, या संकेत दीजिए दबाइए।', "tech": 'तकनीकी जानकारी (शिक्षक के लिए)',
        "chat_bonus": "बोनस प्रश्न का उत्तर लिखिए", "chat_learned": "क्या सीखा, अपने शब्दों में", "bonus_res": {"right": "बोनस सही", "right after hint": "बोनस संकेत के बाद सही", "saw the method": "बोनस: तरीका देखा"},
        "hint": "संकेत",
        "nav": ["ट्यूटर", "मेरी कॉपी"],
        "graph_title": "ग्राफ़ से देखिए", "graph_btn": "ग्राफ़ दिखाइए",
        "copy_title": "मेरी कॉपी", "copy_sub": "हर प्रश्न जो आपने पूरा किया, और कितनी मदद लगी",
        "copy_empty": "अभी यहाँ कुछ नहीं है। एक प्रश्न पूरा कीजिए, वह यहाँ आ जाएगा।",
        "copy_chart": "हर प्रश्न पर कितने संकेत", "copy_trend": "संकेत कम होते जा रहे हैं, यानी बात समझ आ रही है",
        "attempt": "प्रश्न", "found_line": "लाइन", "self_yes": "खुद पकड़ी", "self_no": "लाल बॉक्स से पता चला",
        "fixed_yes": "खुद ठीक किया", "fixed_no": "अभी ठीक नहीं हुआ",
        "tagline": "गलती वाली लाइन ढूँढिए, फिर खुद ठीक कीजिए",
        "name": "आपका नाम", "language": "भाषा", "voice": "जवाब बोलकर सुनाइए",
        "notebook": "आपकी नोटबुक", "fixed": "खुद ठीक किया", "not_yet": "अभी नहीं", "hints": "संकेत",
        "map_btn": "कक्षा 9–10 का नक्शा", "new_btn": "नया प्रश्न",
        "steps": ["फ़ोटो", "पढ़ाई जाँचें", "गलती पकड़ें", "खुद सुधारें"],
        "upload_title": "अपना हल दिखाइए",
        "upload_sub": "प्रश्न और आपका लिखा हल, एक फ़ोन फ़ोटो में",
        "photo": "नोटबुक की फ़ोटो", "sample": "या एक नमूना पेज आज़माइए",
        "how_title": "यह कैसे काम करता है",
        "how": ["मैं आपका पेज बिल्कुल वैसा ही पढ़ता हूँ, गलतियों के साथ",
                "आप बताइए कौन-सी लाइन गलत लगती है",
                "मैं असली गलती लाल रंग से मार्क करता हूँ, और ठीक आप खुद करते हैं"],
        "read_btn": "मेरा हल पढ़िए", "reading": "आपकी लिखावट जैसी है वैसी ही पढ़ रहा हूँ",
        "confirm_title": "देखिए मैंने क्या पढ़ा",
        "confirm_sub": "मैंने आपका पेज बिल्कुल वैसा ही लिखा है, गलतियों के साथ, ताकि हम आपकी सोच जाँचें। "
                       "कुछ गलत पढ़ा हो तो यहीं ठीक कर दीजिए।",
        "question": "प्रश्न", "col_line": "लाइन", "col_wrote": "आपने लिखा", "col_maths": "गणित",
        "confirm_btn": "हाँ, मैंने यही लिखा है", "checking": "पहले खुद हल कर रहा हूँ, फिर आपकी हर लाइन जाँच रहा हूँ",
        "locate_title": "गलती पकड़िए", "locate_note": "अभी कोई संकेत नहीं। खुद ढूँढना ही आधी पढ़ाई है।",
        "line": "लाइन",
        "tutor_title": "अब खुद सुधारिए", "solved_title": "हल हो गया, आपने खुद किया", "correct_title": "हर लाइन सही है",
        "correct_msg": "मैंने हर लाइन जाँची, कोई भी लाइन उत्तर नहीं बदलती।",
        "chat_fix": "जवाब दीजिए, पूछिए, या सही लाइन लिखिए", "chat_final": "अगली लाइन या अंतिम उत्तर लिखिए",
        "chat_explain": "एक लाइन में: गलती क्यों हुई थी", "thinking": "सोच रहा हूँ",
        "box": "Check this line", "box_found": "You found it",        # drawn on the photo: PIL's font has no Devanagari
        "stamp": "शाबाश",
        "road_title": "कहाँ से आया, कहाँ जाएगा",
        "legend": ["यह अध्याय", "गलती यहाँ से आती है", "पहले ज़रूरी", "आगे कक्षा 11–12 में"],
        "map_title": "कक्षा 9–10 गणित: क्या किसके लिए ज़रूरी है",
        "map_toggle": "आगे कक्षा 11–12 में कहाँ काम आता है (JEE, कॉमर्स)",
        "map_note": "तीर का अर्थ: “इसके लिए ज़रूरी है”। NCERT का संशोधित पाठ्यक्रम",
    },
}
STAGES = ["upload", "confirm", "locate", "tutor"]
HELP_NAMES = {"L1_point": "point at the line", "L2_check": "try with a number", "L3_concept": "explain the idea",
              "L4_simpler": "an easier question", "L5_example": "a worked example"}
CONFIDENCE = {"high": "very sure", "medium": "fairly sure", "low": "not sure"}
CHECK = {"ok": "right", "wrong": "wrong", "unverifiable": "couldn't check"}

ss = st.session_state
ss.setdefault("stage", "upload")
T = UI[ss.get("lang", "English")]

# ---------------------------------------------------------------- the one CSS block
# Notebook: paper #f7f4ee, graphite #1f1b16, blue ink #1e3a8a (controls), red pen #c62828
# (mistakes only), printed margin #e3a7a2 (the signature: a notebook margin down the
# tutor's side of the chat). 4px spacing grid; one easing curve.
st.markdown("""
<style>
/* cream notebook paper; ink blue = the student and the controls; green = right / done;
   amber = hints; red = mistakes only */
:root { --paper:#fbf3dc; --card:#fffaf0; --raised:#f3e7c4; --hair:#e3d3a6; --graphite:#2a2418;
        --secondary:#574b36; --muted:#6f6249; --ink:#1e3a8a; --ink-wash:#e7edf9; --ink-line:#9fb3e0;
        --green:#256b2a; --green-wash:#e2f0df; --amber:#9a5b00; --amber-line:#e0a526; --amber-wash:#fdedc8;
        --red-pen:#c62828; --red-wash:#fbe7e4; --margin:#e3a7a2; --ease:cubic-bezier(0.22,1,0.36,1); }
/* faint ruled lines on the page, like a copy */
[data-testid="stMain"] { background-color:var(--paper);
    background-image:repeating-linear-gradient(to bottom, transparent 0 31px, rgba(30,58,138,0.10) 31px 32px); }
h1 { color:var(--ink) !important; }
[data-testid="stDecoration"] { display:none; }
.block-container { padding-top:32px; padding-bottom:64px; max-width:1440px; }
h1 { font-weight:500; letter-spacing:-0.01em; margin-bottom:4px !important; }
p, li { line-height:1.55; }

/* sidebar */
[data-testid="stSidebar"] .gp-wordmark { font-size:20px; font-weight:600; color:var(--graphite); line-height:1; margin:4px 0 8px; }
[data-testid="stSidebar"] .gp-tagline { font-size:14px; color:var(--secondary); margin-bottom:24px; }
[data-testid="stSidebar"] .gp-note { font-size:13px; color:var(--muted); margin:0 0 8px; }
[data-testid="stSidebar"] .gp-note b { color:var(--graphite); font-weight:500; }

/* stage header: steps, title, subtitle */
.gp-steps { display:flex; gap:24px; font-size:13px; color:var(--muted); margin:0 0 16px; }
.gp-steps span { display:flex; gap:8px; align-items:baseline; }
.gp-steps i { font-style:normal; font-family:'JetBrains Mono',monospace; font-size:12px; }
.gp-steps span { padding:2px 10px; border-radius:999px; }
.gp-steps .on { color:#fff; background:var(--ink); font-weight:500; }
.gp-steps .done { color:var(--green); background:var(--green-wash); }
.gp-sub { font-size:17px; color:var(--secondary); max-width:46rem; margin:0 0 24px; }

/* the hero: the student's own page */
[data-testid="stImage"] img { border-radius:12px; border:1px solid var(--hair); box-shadow:0 1px 2px rgba(0,0,0,0.05); }

/* quiet panels */
.gp-how { border-left:1px solid var(--hair); padding:4px 0 4px 20px; }
.gp-how h4 { font-size:14px; font-weight:500; color:var(--secondary); margin:0 0 12px; padding:0; }
.gp-how ol { margin:0; padding-left:20px; color:var(--secondary); font-size:15px; }
.gp-how li { margin-bottom:8px; }
.gp-lead { font-size:19px; line-height:1.45; color:var(--graphite); margin:4px 0 8px; }
.gp-muted { font-size:14px; color:var(--muted); margin:0 0 16px; }

/* controls: blue ink, no glow, no scale on hover */
.stButton button, .stDownloadButton button { min-height:40px; border-radius:8px; font-weight:500;
    transition:background-color 150ms var(--ease), border-color 150ms var(--ease), color 150ms var(--ease); }
.stButton button:active { transform:scale(0.98); }
.stButton button:focus-visible { outline:2px solid var(--ink); outline-offset:2px; }

/* locate: the lines read like the page, left-aligned, maths in mono */
[class*="st-key-pick"] button { justify-content:flex-start; text-align:left; padding:8px 16px; min-height:44px; }
[class*="st-key-pick"] button > div, [class*="st-key-pick"] button [data-testid="stMarkdownContainer"] {
    justify-content:flex-start; width:100%; text-align:left; }
[class*="st-key-pick"] button p { font-size:15px; color:var(--muted); text-align:left; }
[class*="st-key-pick"] button code { background:transparent; font-size:15px; color:var(--graphite); padding:0; }
.st-key-pick_none button { color:var(--secondary); }

/* chat: tutor on the margin side of the notebook, student on paper */
[data-testid="stChatMessage"] { background:transparent; padding:8px 0 8px 16px; gap:12px; }
[class*="st-key-msg_tutor"] [data-testid="stChatMessage"] { background:var(--ink-wash); border-left:3px solid var(--ink-line);
    border-radius:4px 12px 12px 4px; padding:12px 16px; margin-bottom:8px; }
[class*="st-key-msg_student"] [data-testid="stChatMessage"] { background:var(--card); border:1px solid var(--hair);
    border-radius:12px; padding:8px 16px; margin-bottom:8px; }
[class*="st-key-msg_student"] [data-testid="stChatMessage"] p { color:var(--ink); font-weight:500; }
[data-testid="stChatMessage"] p { font-size:16px; }
[data-testid="stChatMessage"] code { font-size:15px; }

/* the success mark: blue ink, never red */
.gp-stamp { display:flex; align-items:center; gap:16px; margin:0 0 16px; padding:8px 16px;
            background:var(--green-wash); border-radius:12px; }
.gp-stamp svg { width:56px; height:44px; flex:none; }
.gp-stamp path { fill:none; stroke:var(--green); stroke-width:4; stroke-linecap:round; stroke-linejoin:round; }
.gp-stamp .seal { color:var(--green); font-weight:600; font-size:20px; padding:4px 16px; border:2px solid var(--green);
                  border-radius:8px; outline:1px solid var(--green); outline-offset:3px; transform:rotate(-5deg); }
.gp-stamp .what { color:var(--secondary); font-size:15px; }
.gp-stamp.fresh path { stroke-dasharray:90; stroke-dashoffset:90; animation:gp-draw 600ms var(--ease) 120ms forwards; }
.gp-stamp.fresh .seal { opacity:0; animation:gp-in 400ms var(--ease) 500ms forwards; }
@keyframes gp-draw { to { stroke-dashoffset:0; } }
@keyframes gp-in { from { opacity:0; transform:rotate(-5deg) translateY(8px); } to { opacity:1; transform:rotate(-5deg) translateY(0); } }
@media (prefers-reduced-motion: reduce) { .gp-stamp.fresh path, .gp-stamp.fresh .seal { animation:none; stroke-dashoffset:0; opacity:1; } }

/* expanders and the roadmap legend */
[data-testid="stExpander"] details { border:1px solid var(--hair); border-radius:12px; background:var(--card); }
[data-testid="stExpander"] summary p { font-weight:500; }
.gp-legend { display:flex; flex-wrap:wrap; gap:8px 20px; font-size:13px; color:var(--secondary); margin-top:8px; }
.gp-legend span { display:flex; align-items:center; gap:8px; }
.gp-legend i { width:16px; height:12px; border-radius:4px; display:inline-block; }
.gp-legend .ch { background:var(--ink); }
.gp-legend .gap { background:var(--amber-wash); border:2px solid var(--amber-line); }
.gp-legend .pre { background:var(--card); border:1px solid var(--muted); }
.gp-legend .next { background:var(--green-wash); border:1.5px solid var(--green); }
.gp-teacher { font-size:14px; color:var(--secondary); }

/* Meri Copy: one entry per finished question, like dated pages in a copy */
/* graph panel = a hint: amber */
.st-key-graph_panel { background:var(--amber-wash); border:1px solid var(--amber-line); border-radius:12px; padding:12px 16px; }
.st-key-graph_panel strong { color:var(--amber); }

/* the session ending: recap (red = where, amber = why, green = the right way), bonus, saved */
.gp-recap { background:var(--card); border:1px solid var(--hair); border-radius:12px; padding:4px 16px; margin:8px 0 16px; }
.gp-recap .row { display:grid; grid-template-columns:150px 1fr; gap:16px; padding:12px 0 12px 12px; border-left:3px solid; margin:8px 0; }
.gp-recap .row + .row { border-top:1px solid var(--hair); }
.gp-recap .where { border-left-color:var(--red-pen); } .gp-recap .where .k { color:var(--red-pen); }
.gp-recap .why { border-left-color:var(--amber-line); } .gp-recap .why .k { color:var(--amber); }
.gp-recap .method { border-left-color:var(--green); } .gp-recap .method .k { color:var(--green); }
.gp-recap .k { font-weight:600; font-size:14px; } .gp-recap .v { font-size:15px; color:var(--graphite); }
.gp-recap ol { margin:0; padding-left:20px; } .gp-recap code { background:transparent; color:var(--graphite); }
.gp-bonus { background:var(--ink-wash); border:1px solid var(--ink-line); border-radius:12px; padding:12px 16px; margin:0 0 12px; color:var(--graphite); }
.gp-bonus .k { font-size:12px; font-weight:600; color:var(--ink); letter-spacing:0.02em; }
.gp-bonus .q { font-family:'JetBrains Mono',monospace; font-size:17px; color:var(--ink); margin-top:4px; }
.gp-saved { background:var(--green-wash); color:var(--green); font-weight:600; border-radius:12px; padding:12px 16px; margin:8px 0 12px; }

/* what to type next */
.gp-next { background:var(--card); border:1px solid var(--ink-line); border-left:3px solid var(--ink); border-radius:4px 12px 12px 4px;
           padding:10px 16px; margin:8px 0; }
.gp-next .k { font-size:12px; font-weight:600; color:var(--ink); }
.gp-next code { background:var(--ink-wash); color:var(--ink); }

/* leak guard: no "view data" toolbar on the hint graph (the table would list the roots) */
.st-key-graph_panel [data-testid="stElementToolbar"] { display:none !important; }
.gp-entry { border-left:3px solid var(--green); padding:4px 0 4px 16px; margin:0 0 20px; }
.gp-entry .when { font-family:'JetBrains Mono',monospace; font-size:12px; color:var(--muted); }
.gp-entry .q { font-size:17px; color:var(--graphite); margin:2px 0; }
.gp-entry .m { font-size:15px; color:var(--secondary); margin:0 0 4px; }
.gp-entry .meta { font-size:13px; color:var(--muted); }
.gp-entry .note { font-size:14px; color:var(--secondary); margin-top:4px; }
</style>
""", unsafe_allow_html=True)


def stage_header(title: str, sub: str | None = None) -> None:
    """Where the student is (1 Photo · 2 Check · 3 Find · 4 Fix), then the stage title."""
    now = STAGES.index(ss.stage)
    steps = "".join(f'<span class="{"on" if i == now else "done" if i < now else ""}"><i>{i + 1}</i>{name}</span>'
                    for i, name in enumerate(T["steps"]))
    st.markdown(f'<div class="gp-steps">{steps}</div>', unsafe_allow_html=True)
    st.title(title, anchor=False)
    if sub:
        st.markdown(f'<p class="gp-sub">{sub}</p>', unsafe_allow_html=True)


def hero(img, ratio=(1.2, 1)):
    """The student's own page is the hero. A wide strip (like most notebook crops) gets the
    full width so the red box is big enough to read; a tall phone photo sits beside the work.
    Returns (photo slot, work slot)."""
    if img.width / img.height > 1.8:
        photo = st.container()
        work = st.columns([1.6, 1])[0]
        return photo, work
    return st.columns(list(ratio), gap="large")


def stamp(fresh: bool, what: str) -> None:
    """The teacher's mark in the margin when a student gets there: a hand-drawn tick and a
    Shabaash seal, in blue ink (red is only ever used for mistakes)."""
    st.markdown(f"""<div class="gp-stamp{' fresh' if fresh else ''}">
      <svg viewBox="0 0 56 44" aria-hidden="true"><path d="M5 25 C 10 28, 15 33, 20 39 C 27 26, 38 13, 51 5"/></svg>
      <span class="seal">{T['stamp']}</span><span class="what">{what}</span></div>""", unsafe_allow_html=True)


def chat_bubble(role: str, text: str, key: str, speak_it: bool = False) -> None:
    role = "tutor" if role == "tutor" else "student"
    avatar = ":material/school:" if role == "tutor" else ":material/edit:"
    with st.container(key=f"msg_{role}_{key}"), st.chat_message("assistant" if role == "tutor" else "user", avatar=avatar):
        st.markdown(text)
        if speak_it and role == "tutor":
            audio = speak(text, ss.get("lang", "English"))
            if audio:
                st.audio(audio, format="audio/mp3", autoplay=True)


def next_step(text: str) -> None:
    st.markdown(f'<div class="gp-next"><div class="k">{T["step_title"]}</div><div>{text}</div></div>', unsafe_allow_html=True)


def fix_step(S: dict) -> str:
    """What to type now, as a template with blanks: never the answer."""
    ref, t = S["ref"], S["ref"]["target"]
    if S["phase"] == "fix":
        kind = ending.kind(ref)
        tpl = f"{t} = a + _ × d" if kind == "ap" else "___ = 0" if kind in ("zero", "factor") else "… = …"
        return T["step_fix"].format(n=S["diag"]["first_error_line"], tpl=f"<code>{tpl}</code>")
    return T["step_final"].format(tpl=f"<code>{t} = {', '.join('?' * len(ref['answers']))}</code>")


def send(S: dict, msg: str) -> None:
    S["messages"].append({"role": "student", "content": msg})
    with st.spinner(T["thinking"]):
        try:
            out = pipeline.tutor_turn(S, msg, ss.get("lang", "English"))
        except Exception as e:  # an unexpected bug must not show a stack trace to the student
            S.setdefault("errors", []).append(f"{type(e).__name__}: {str(e)[:200]}")
            out = {"reply": T["sorry_reply"], "solved": False}
    S["messages"].append({"role": "tutor", "content": out["reply"]})


def sync_language(S: dict) -> None:
    """Language changed mid-question: try the hints again in the new language (cached after one
    call in live mode). If that isn't possible (demo mode), keep them and say so."""
    lang_now = ss.get("lang", "English")
    if S.setdefault("lang", lang_now) == lang_now:
        return
    if S.get("lang_tried") != lang_now:
        S["lang_tried"] = lang_now
        with st.spinner(T["thinking"]):
            pipeline.relanguage(S, lang_now)
    if S["lang"] != lang_now:
        st.info(T["lang_note"])


def save_session(S: dict) -> None:
    """The session goes to Meri Copy only once its ending is done, and only once."""
    E = S["end"]
    if E.get("saved"):
        return
    d = S["diag"]
    remember(ss.get("student", ""), d.get("misconception", "") if not d["all_correct"] else "", True,
             S["level"] + 1, note=E.get("note", ""), question=S["question"], line=d.get("first_error_line"),
             self_located=S.get("self_located"), bonus=E.get("result"))
    E["saved"] = True
    S["events"].append(f"session saved ({E['kind']}{': ' + E['result'] if E.get('result') else ''})")


def session_ending(S: dict) -> None:
    """recap -> activity (explain-back or a bonus question) -> saved -> next question."""
    L = ss.get("lang", "English")
    t = ending.TEXT[L]
    E = S.setdefault("end", {"kind": ending.activity(S), "step": "activity", "log": [], "tries": 0})

    R = ending.recap(S, L)                     # the method is revealed only now, after solving
    rows = []
    if R["where"][0]:
        rows.append(("where", t["where"], f'{T["line"]} {R["where"][0]}&ensp;<code>{R["where"][1]}</code>'))
    if R["why"]:
        rows.append(("why", t["why"], R["why"]))
    if R["method"]:
        rows.append(("method", t["method"], "<ol>" + "".join(f"<li>{m}</li>" for m in R["method"]) + "</ol>"))
    if rows:
        st.markdown('<div class="gp-recap">' + "".join(
            f'<div class="row {k}"><div class="k">{label}</div><div class="v">{v}</div></div>' for k, label, v in rows)
            + "</div>", unsafe_allow_html=True)

    if E["kind"] == "bonus":
        E.setdefault("bonus", ending.make_bonus(S["ref"], seed=f"{S['question']}|bonus"))
        b = E["bonus"]
        st.markdown(f'<div class="gp-bonus"><div class="k">Bonus</div><div>{t["bonus_intro"]}</div>'
                    f'<div class="q">{b["question"]}</div></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<p class="gp-lead">{t["learned"]}</p>', unsafe_allow_html=True)
    for i, (role, text) in enumerate(E["log"]):
        chat_bubble(role, text, f"e{i}")

    if E["step"] == "activity":
        if E["kind"] == "bonus":
            next_step(T["step_bonus"].format(tpl=f'<code>{b["target"]} = ...</code>'))
            ans = st.chat_input(T["chat_bonus"], key="chat_bonus")
            if ans:
                E["log"].append(("student", ans))
                if ending.check_bonus(b, ans):                     # SymPy decides
                    E["result"] = "right" if E["tries"] == 0 else "right after hint"
                    E["log"].append(("tutor", t["bonus_right"]))
                    E["step"] = "saved"
                elif E["tries"] == 0:
                    E["tries"] = 1
                    E["log"].append(("tutor", f'{t["bonus_wrong"]} {ending.hint(b, L)}'))
                else:
                    E["result"] = "saw the method"
                    E["log"].append(("tutor", t["bonus_shown"] + "\n\n" + "  \n".join(f"`{x}`" for x in b["steps"])))
                    E["step"] = "saved"
                S["events"].append(f"bonus answer {ans}: {E.get('result', 'hint given')}")
                st.rerun()
        else:
            next_step(T["step_learned"])
            note = st.chat_input(T["chat_learned"], key="chat_learned")
            if note:
                E["note"] = note
                E["log"].append(("student", note))
                E["log"].append(("tutor", pipeline.record_explanation(S, note, L)))
                E["step"] = "saved"
                st.rerun()
    if E["step"] == "saved":
        save_session(S)
        st.markdown(f'<div class="gp-saved">{t["saved"]} ✓</div>', unsafe_allow_html=True)
        if st.button(t["next"], type="primary", icon=":material/arrow_forward:", key="next_q"):
            for k in ["stage", "img", "jpeg", "tx", "state", "ref", "pick"]:
                ss.pop(k, None)
            st.rerun()


@st.dialog(T["map_title"], width="large")
def full_map():
    ahead = st.toggle(T["map_toggle"], value=False)
    streams = ("class9", "class10", "jee", "commerce") if ahead else ("class9", "class10")
    st.graphviz_chart(roadmap.dot(streams=streams))
    st.caption(T["map_note"])


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f'<div class="gp-wordmark">Galti Pakdo</div><div class="gp-tagline">{T["tagline"]}</div>',
                unsafe_allow_html=True)
    page = st.segmented_control("Page", T["nav"], default=T["nav"][0], key=f"page_{ss.get('lang', 'English')}",
                                label_visibility="collapsed") or T["nav"][0]
    student = st.text_input(T["name"], value=ss.get("student", "Riya"), key="student")
    if ss.stage != "upload":
        st.radio(T["language"], list(UI), horizontal=True, key="lang")
    voice = st.toggle(T["voice"], value=False)

    if st.button(T["map_btn"], icon=":material/account_tree:", width="stretch"):
        full_map()
    if st.button(T["new_btn"], icon=":material/restart_alt:", width="stretch"):
        for k in ["stage", "img", "jpeg", "tx", "state", "ref", "pick"]:
            ss.pop(k, None)
        st.rerun()

lang = ss.get("lang", "English")

# ---------------------------------------------------------------- Meri Copy: the student's own log
if page == T["nav"][1]:
    st.title(T["copy_title"], anchor=False)
    st.markdown(f'<p class="gp-sub">{T["copy_sub"]}</p>', unsafe_allow_html=True)
    log = load_memory(student)                      # real finished sessions only; nothing seeded
    if not log:
        st.markdown(f'<p class="gp-muted">{T["copy_empty"]}</p>', unsafe_allow_html=True)
        st.stop()
    c1, c2 = st.columns([1, 1.3], gap="large")
    with c1:
        df = pd.DataFrame({"attempt": range(1, len(log) + 1), "hints": [e.get("hints_used", 0) for e in log]})
        base = alt.Chart(df).encode(
            x=alt.X("attempt:O", axis=alt.Axis(title=T["attempt"], labelAngle=0)),
            y=alt.Y("hints:Q", axis=alt.Axis(title=None, tickMinStep=1), scale=alt.Scale(domain=[0, 5])))
        chart = (base.mark_line(color="#1e3a8a", strokeWidth=2) + base.mark_point(color="#1e3a8a", filled=True, size=80))
        st.markdown(f"**{T['copy_chart']}**")
        st.altair_chart(chart.properties(height=220).configure(background="transparent", font="Mukta")
                        .configure_view(stroke=None).configure_axis(gridColor="#e2dacb", domainColor="#e2dacb",
                                                                    labelColor="#7b7266", titleColor="#7b7266"),
                        width="stretch")
        st.caption(T["copy_trend"])
    with c2:
        for e in reversed(log):
            self_loc = {True: T["self_yes"], False: T["self_no"]}.get(e.get("self_located"))
            meta = " · ".join(x for x in [
                f'{T["found_line"]} {e["line"]}' if e.get("line") else "",
                f'{e.get("hints_used", 0)} {T["hint"] if e.get("hints_used") == 1 else T["hints"]}', self_loc or "",
                T["fixed_yes"] if e.get("fixed_by_self") else T["fixed_no"],
                T["bonus_res"].get(e.get("bonus") or "", "")] if x)
            note = f'<div class="note">“{e["note"]}”</div>' if e.get("note") else ""
            st.markdown(f'<div class="gp-entry"><div class="when">{e.get("date", "")}</div>'
                        f'<div class="q">{e.get("question") or "—"}</div><div class="m">{e.get("misconception", "")}</div>'
                        f'<div class="meta">{meta}</div>{note}</div>', unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------------------- 1. upload + transcribe
if ss.stage == "upload":
    stage_header(T["upload_title"], T["upload_sub"])
    st.radio(T["lang_pick"], list(UI), horizontal=True, key="lang")
    c1, c2 = st.columns([1.35, 1], gap="large")
    with c2:
        samples = sorted(p.name for p in SAMPLES.glob("*.jp*g")) if SAMPLES.exists() else []
        pick = st.selectbox(T["sample"], ["—"] + samples)
        steps = "".join(f"<li>{s}</li>" for s in T["how"])
        st.markdown(f'<div class="gp-how"><h4>{T["how_title"]}</h4><ol>{steps}</ol></div>', unsafe_allow_html=True)
    with c1:
        up = st.file_uploader(T["photo"], type=["jpg", "jpeg", "png", "heic", "webp"])
        raw = up.getvalue() if up else (SAMPLES / pick).read_bytes() if pick != "—" else None
        if raw:
            img, jpeg = load_photo(raw)
            st.image(img, width="stretch")
            if st.button(T["read_btn"], type="primary", icon=":material/document_scanner:"):
                with st.spinner(T["reading"]):
                    try:
                        ss.tx = pipeline.transcribe(jpeg)
                    except Exception as e:  # model / network failure, or a new photo in demo mode
                        st.warning(T["sorry_read"])
                        with st.expander(T["tech"]):
                            st.caption(f"{type(e).__name__}: {str(e)[:300]}")
                        st.stop()
                ss.img, ss.jpeg, ss.stage = img, jpeg, "confirm"
                st.rerun()

# ---------------------------------------------------------------- 2. student confirms transcription
elif ss.stage == "confirm":
    stage_header(T["confirm_title"], T["confirm_sub"])
    c1, c2 = hero(ss.img)
    with c1:
        st.image(draw_boxes(ss.img, ss.tx["lines"]), width="stretch")
    with c2:
        q = st.text_area(T["question"], ss.tx.get("question", ""), height=80)
        df = pd.DataFrame([{"line": ln["line_no"], "you wrote": ln["text"], "maths": ln["sympy"]} for ln in ss.tx["lines"]])
        edited = st.data_editor(df, num_rows="dynamic", width="stretch", hide_index=True,
                                column_config={"line": st.column_config.NumberColumn(T["col_line"], disabled=True, width="small"),
                                               "you wrote": st.column_config.TextColumn(T["col_wrote"]),
                                               "maths": st.column_config.TextColumn(T["col_maths"],
                                                                                    help="Machine-readable form used by the checker")})
        if st.button(T["confirm_btn"], type="primary", icon=":material/check:"):
            orig = {ln["line_no"]: ln for ln in ss.tx["lines"]}
            lines = []
            for i, r in enumerate(edited.to_dict("records"), start=1):
                # match boxes by the ORIGINAL line number, not the row position, so deleting
                # or adding a row doesn't shift every red box onto the wrong line
                src = orig.get(int(r["line"])) if pd.notna(r.get("line")) else None
                text = str(r["you wrote"]) if pd.notna(r["you wrote"]) else ""
                maths = str(r["maths"]) if pd.notna(r["maths"]) else ""
                if src is None or (text != src.get("text") and maths == src.get("sympy")):
                    maths = verify.checkable("", text)   # student fixed a misread: re-derive the maths
                lines.append({"line_no": i, "text": text, "sympy": maths or text,
                              "box_2d": src.get("box_2d") if src else None})
            with st.spinner(T["checking"]):
                try:
                    ref = pipeline.solve(q)
                    diag = pipeline.diagnose(q, lines, ref, lang)
                except Exception as e:  # model / network failure, or not cached in demo mode
                    st.warning(T["sorry_check"])
                    with st.expander(T["tech"]):
                        st.caption(f"{type(e).__name__}: {str(e)[:300]}")
                    st.stop()
            ss.state = pipeline.new_state(q, lines, ref, diag)
            ss.state["lang"] = lang
            ss.stage = "tutor" if diag["all_correct"] else "locate"
            st.rerun()

# ---------------------------------------------------------------- 3. "Pehle khud pakdo": student finds the line first
elif ss.stage == "locate":
    S = ss.state
    stage_header(T["locate_title"])
    c1, c2 = hero(ss.img)
    with c1:
        st.image(draw_boxes(ss.img, S["lines"]), width="stretch")      # numbered grey boxes, no red box yet
    with c2:
        st.markdown(f'<p class="gp-lead">{pipeline.MSG[lang]["locate"]}</p><p class="gp-muted">{T["locate_note"]}</p>',
                    unsafe_allow_html=True)
        for ln in S["lines"]:
            if st.button(f"{T['line']} {ln['line_no']} `{ln['text']}`", key=f"pick{ln['line_no']}", width="stretch"):
                ss.pick = ln["line_no"]
        if st.button(pipeline.MSG[lang]["no_idea"], key="pick_none", icon=":material/help_outline:", width="stretch"):
            ss.pick = None
        if "pick" in ss:
            opening = pipeline.self_locate(S, ss.pop("pick"), lang)
            S["messages"].append({"role": "tutor", "content": opening})
            ss.stage = "tutor"
            st.rerun()

# ---------------------------------------------------------------- 4. tutoring
elif ss.stage == "tutor":
    S = ss.state
    sync_language(S)
    diag = S["diag"]
    stage_header(T["correct_title"] if diag["all_correct"] else T["solved_title"] if S["solved"] else T["tutor_title"])

    # 1. the student's page (hero). 2. the chat DIRECTLY under it, so the input is never pushed
    # below the graph, the roadmap or the teacher view, whatever the self-locate outcome was.
    photo = st.container() if ss.img.width / ss.img.height > 1.8 else st.columns([1, 1])[0]
    with photo:
        if diag["all_correct"]:
            st.image(ss.img, width="stretch")
        elif diag["confidence"] == "low":   # SymPy proved nothing wrong: never point a red box
            st.image(draw_boxes(ss.img, S["lines"]), width="stretch")
        else:
            label = T["box_found"] if S.get("self_located") else T["box"]
            st.image(draw_boxes(ss.img, S["lines"], diag["first_error_line"], label), width="stretch")
    work = st.columns([1.6, 1])[0]
    with work:
        if diag["all_correct"] or S["solved"]:
            stamp(fresh=not S.get("_stamped"), what=T["correct_msg"] if diag["all_correct"] else "")
            S["_stamped"] = True
        for i, m in enumerate(S["messages"]):
            chat_bubble(m["role"], m["content"], f"m{i}", speak_it=voice and i == len(S["messages"]) - 1)
        G = graphs.for_state(S, lang)
        if not S["solved"] and not diag["all_correct"]:
            next_step(fix_step(S))
            q1, q2, q3 = st.columns(3)
            if q1.button(T["qr_confused"], key="qr_confused", icon=":material/help_outline:", width="stretch"):
                send(S, T["qr_confused"])
                st.rerun()
            if q2.button(T["qr_hint"], key="qr_hint", icon=":material/lightbulb:", width="stretch"):
                S["messages"].append({"role": "student", "content": T["qr_hint"]})
                S["messages"].append({"role": "tutor", "content": pipeline.ask_hint(S)["reply"]})
                st.rerun()
            if G and not graphs.unlocked(S) and q3.button(T["qr_graph"], key="qr_graph", icon=":material/show_chart:",
                                                          width="stretch"):
                S["graph_open"] = True
                S["events"].append("asked to see the graph")
                st.rerun()
            msg = st.chat_input(T["chat_fix"] if S["phase"] == "fix" else T["chat_final"], key="chat_main")
            if msg:
                send(S, msg)
                st.rerun()
        else:
            session_ending(S)

        # 3. "Graph se dekho": the same mistake as a picture (unlocks at L2 / when confused / on request)
        if G and graphs.unlocked(S):
            with st.container(key="graph_panel"):
                st.markdown(f"**{T['graph_title']}**")
                st.altair_chart(G["chart"], width="stretch")
                st.caption(G["caption"])

    # "Kahan se aaya, kahan jayega": where this mistake comes from, where the idea leads.
    # Keyword rules over the question + misconception (tutor/roadmap.py): no API call.
    if "roadmap" not in S:
        ch = roadmap.chapter_for(S["question"], [ln.get("text", "") for ln in S["lines"]])
        gap, why = (roadmap.gap_for(ch, diag.get("misconception", ""), diag.get("error_type", ""))
                    if ch and not diag["all_correct"] else (None, "basics"))
        S["roadmap"] = {"chapter": ch, "gap": gap, "reason": why}
    R = S["roadmap"]
    if R["chapter"]:
        with st.expander(T["road_title"], icon=":material/route:"):
            st.markdown(roadmap.sentence(lang, R["chapter"], R["gap"], R["reason"]))
            st.graphviz_chart(roadmap.dot(R["chapter"], R["gap"], focus=True))
            keys = ["ch", "gap", "pre", "next"] if R["gap"] else ["ch", "pre", "next"]
            names = dict(zip(["ch", "gap", "pre", "next"], T["legend"], strict=True))
            st.markdown('<div class="gp-legend">' + "".join(f'<span><i class="{k}"></i>{names[k]}</span>' for k in keys)
                        + "</div>", unsafe_allow_html=True)

    # for the teacher (and for Stage 2): how the tutor decided, in plain words
    with st.expander("How the tutor decided", icon=":material/fact_check:"):
        ref = S["ref"]
        checked = "double-checked by the maths checker" if ref.get("verified_by_sympy") else "worked out by AI, not double-checked"
        st.markdown(f"**Correct answer:** {', '.join(ref['answers'])} ({checked})")
        if not diag["all_correct"]:
            lvl = pipeline.LEVELS[S["level"]]
            st.markdown(f"**Mistake is on:** line {diag['first_error_line']} ({CONFIDENCE[diag['confidence']]})  \n"
                        f"**What went wrong:** {diag.get('misconception', '')}  \n"
                        f"**Help level:** {S['level'] + 1} of {len(pipeline.LEVELS)} ({HELP_NAMES[lvl]})")
        st.dataframe(pd.DataFrame([{"Line": c.line_no, "Student wrote": c.text, "Check": CHECK[c.status], "Why": c.detail}
                                   for c in diag["checks"]]), hide_index=True, width="stretch")
        if S["events"]:
            st.markdown(f"**What {student or 'the student'} did**\n\n"
                        + "\n".join(f"{i}. {e}" for i, e in enumerate(S["events"], 1)))
        if st.toggle("Technical details", key="tech_details"):
            rows = [f"Teacher note: {diag.get('teacher_note', '')}" if diag.get("teacher_note") else "",
                    f"Error type: {diag.get('error_type', '')}" if diag.get("error_type") else "",
                    f"Phase: {S['phase']} · wrong fixes {S['wrong_fixes']} · confused {S['confused']} · "
                    f"answer leaks blocked {S['leaks_blocked']}" + (f" · profile {S['profile']}" if S.get("profile") else ""),
                    ("Hints replaced by the leak guard: " + ", ".join(HELP_NAMES[k] for k in diag["ladder_replaced"]))
                    if diag.get("ladder_replaced") else "",
                    f"Boxes: {ss.tx.get('box_note', 'model boxes')}",
                    f"Model: {llm.PROVIDER} / {llm.MODELS[llm.PROVIDER]}" + (" · demo mode (cached)" if llm.DEMO_MODE else ""),
                    *(f"Model error (the student saw a fallback hint): {e}" for e in S.get("errors", []))]
            st.markdown('<p class="gp-teacher">' + "<br>".join(r for r in rows if r) + "</p>", unsafe_allow_html=True)
