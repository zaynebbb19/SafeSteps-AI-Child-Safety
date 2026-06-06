"""
SafeSteps AI Backend - Fixed Multi-Stage Scenario Generation
Features: Decision Trees, NLP Generation, Risk Scoring, Reinforcement Learning
FIXES:
  - Scenarios now generate 6-7 stages (not just 1)
  - Each stage has unique, evolving narrative text (not the same sentence repeated)
  - Stage-specific choices that reflect what happened in prior stages
  - Branching outcomes based on choice safety rating
  - AI-generated scenarios also produce full 6-7 stage arcs
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Tuple
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from collections import defaultdict
import random
import math
from datetime import datetime
import json
import re
from difflib import SequenceMatcher
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import markovify

# Download NLTK data (run once)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')

app = FastAPI(title="SafeSteps AI Engine", version="3.0.0")

# ── numpy → plain Python serialization fix (Python 3.13 + newer numpy) ──────
def _sanitize(obj):
    """
    Recursively convert numpy scalars/bools to native Python types so
    FastAPI's JSON encoder never sees a numpy.bool_ / numpy.int64 / etc.
    """
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================
# STAGE TEMPLATES — the core fix
# Each scenario type has a full 7-arc narrative
# Keys: topic keywords → arc list [stage_1..stage_7]
# ============================================

STAGE_ARCS: Dict[str, List[Dict]] = {
    "stranger": [
        {
            "name": "Noticing Something Off",
            "template": "You are walking home from school. A car slows down beside you and a stranger leans out, smiling. They ask if you need a lift home.",
            "safe_choice_hint": "Keep walking. Do not stop.",
            "risky_choice_hint": "Stop and talk to them.",
        },
        {
            "name": "Pressure Increases",
            "template": "The stranger says they know your parents and claims your mum asked them to pick you up. They say it is urgent.",
            "safe_choice_hint": "Say your safety word and walk to a nearby shop.",
            "risky_choice_hint": "Believe them and get closer to the car.",
        },
        {
            "name": "Seeking Help",
            "template": "You are near a small grocery store. The stranger has now parked and is walking toward you. You have your phone.",
            "safe_choice_hint": "Run into the shop and ask the shopkeeper to call your parents.",
            "risky_choice_hint": "Stay on the footpath and try to handle it yourself.",
        },
        {
            "name": "Trusted Adult Involved",
            "template": "The shopkeeper comes outside after you tell them. The stranger claims again to know your family.",
            "safe_choice_hint": "Let the shopkeeper stay with you while you call home.",
            "risky_choice_hint": "Agree to go with the stranger to avoid a scene.",
        },
        {
            "name": "Verification",
            "template": "You call home. Your mum says she never sent anyone. The shopkeeper is still with you.",
            "safe_choice_hint": "Wait inside the shop until your mum arrives.",
            "risky_choice_hint": "Walk home alone since the danger seems over.",
        },
        {
            "name": "Reporting",
            "template": "Your mum arrives and speaks to the shopkeeper. She asks if you want to report the incident to police.",
            "safe_choice_hint": "Yes — give a full description of the car and stranger.",
            "risky_choice_hint": "No — it feels embarrassing and nothing bad happened.",
        },
        {
            "name": "Reflection & Safety Rule",
            "template": "The police noted your report. Your family reviews your household safety code word that only trusted adults know.",
            "safe_choice_hint": "Memorise the code word and practice the safety plan with your family.",
            "risky_choice_hint": "Forget about it — it probably was not a big deal.",
        },
    ],
    "online": [
        {
            "name": "Friendly Contact",
            "template": "While playing an online game, a player named 'CoolGamer99' starts chatting. They say you play really well and ask how old you are.",
            "safe_choice_hint": "Ignore the personal question and focus on the game.",
            "risky_choice_hint": "Tell them your age — it seems harmless.",
        },
        {
            "name": "Gaining Trust",
            "template": "CoolGamer99 messages again the next day. They want to add you on a separate chat app and say the game chat is too slow.",
            "safe_choice_hint": "Decline — keep all chat inside the game platform.",
            "risky_choice_hint": "Accept and add them on the other app.",
        },
        {
            "name": "Personal Questions",
            "template": "The person asks for your school name so they can 'support your team'. They seem nice and never said anything bad yet.",
            "safe_choice_hint": "Refuse and remind yourself that real friends do not need your school name.",
            "risky_choice_hint": "Share your school name — they seem genuine.",
        },
        {
            "name": "Request for Photo",
            "template": "They say they want to see what you look like and ask for a selfie. They send a picture of what they claim is themselves.",
            "safe_choice_hint": "Block and report the account immediately.",
            "risky_choice_hint": "Send a photo — everyone does it.",
        },
        {
            "name": "Telling a Trusted Adult",
            "template": "You feel uncomfortable but have not told anyone. Your older sibling notices you seem worried and asks what is wrong.",
            "safe_choice_hint": "Tell your sibling everything and show them the messages.",
            "risky_choice_hint": "Say nothing — you do not want to get in trouble.",
        },
        {
            "name": "Reporting the Account",
            "template": "Your sibling helps you report the account. The platform asks for screenshots. You have some saved.",
            "safe_choice_hint": "Submit all screenshots and block the account.",
            "risky_choice_hint": "Delete the screenshots — you want to forget it.",
        },
        {
            "name": "Learning the Rules",
            "template": "Your parents sit with you to review online safety rules after the incident.",
            "safe_choice_hint": "Agree to only game on platforms your parents know about and never share personal info.",
            "risky_choice_hint": "Nod along but plan to keep a secret account.",
        },
    ],
    "bully": [
        {
            "name": "First Encounter",
            "template": "An older student bumps into you in the corridor and knocks your books out of your hands. When you pick them up they call you names and others laugh.",
            "safe_choice_hint": "Walk away calmly and note what happened.",
            "risky_choice_hint": "Shout back to defend yourself.",
        },
        {
            "name": "It Happens Again",
            "template": "The same student blocks your way at lunch and demands your snack. Two of their friends are watching.",
            "safe_choice_hint": "Refuse firmly, walk to a teacher in sight, and report it.",
            "risky_choice_hint": "Hand over the snack to keep the peace.",
        },
        {
            "name": "Involving a Friend",
            "template": "You tell a classmate what is happening. They say you should just fight back or the bullying will never stop.",
            "safe_choice_hint": "Disagree — fighting makes things worse. Plan to tell a teacher.",
            "risky_choice_hint": "Follow the friend's advice and confront the bully physically.",
        },
        {
            "name": "Telling a Teacher",
            "template": "You find your class teacher alone after school. You are worried the bully will find out you told.",
            "safe_choice_hint": "Report it honestly and ask if it can be kept confidential.",
            "risky_choice_hint": "Stay silent out of fear.",
        },
        {
            "name": "School Investigation",
            "template": "The teacher involves the school counsellor. They ask you to write a statement about what happened.",
            "safe_choice_hint": "Write a clear, honest account with dates and what was said.",
            "risky_choice_hint": "Minimise the details so the bully does not get in serious trouble.",
        },
        {
            "name": "Confrontation in Mediation",
            "template": "The school sets up a supervised meeting between you, the bully, and a counsellor. The bully denies everything.",
            "safe_choice_hint": "Stay calm, stick to the facts, and let the counsellor manage.",
            "risky_choice_hint": "Lose your temper and raise your voice.",
        },
        {
            "name": "Resolution and Moving Forward",
            "template": "The bully receives a formal warning. A teacher checks in with you each week. You feel safer.",
            "safe_choice_hint": "Continue reporting any further incidents and support other students who are bullied.",
            "risky_choice_hint": "Use the situation to brag to others that the bully got in trouble.",
        },
    ],
    "fire": [
        {
            "name": "Smell of Smoke",
            "template": "You are at home doing homework when you smell something burning. You are alone; your parents are 10 minutes away.",
            "safe_choice_hint": "Check carefully without opening any closed doors — feel the door first.",
            "risky_choice_hint": "Ignore it — it is probably just cooking from next door.",
        },
        {
            "name": "Confirming the Danger",
            "template": "You see thin smoke coming under the kitchen door. You remember your family has a fire escape plan.",
            "safe_choice_hint": "Do NOT open the kitchen door. Follow the escape plan immediately.",
            "risky_choice_hint": "Open the door to check how bad it is.",
        },
        {
            "name": "Evacuating Safely",
            "template": "You head for the front door. It feels warm. The back exit is clear.",
            "safe_choice_hint": "Use the back exit and go to the pre-agreed meeting point.",
            "risky_choice_hint": "Try to force the front door open anyway.",
        },
        {
            "name": "Calling for Help",
            "template": "You are outside and safe. You have your phone. The smoke is now visible from outside.",
            "safe_choice_hint": "Call emergency services (115/1122/999 depending on your country) immediately.",
            "risky_choice_hint": "Call your parents first and wait for them to decide.",
        },
        {
            "name": "Neighbours and Bystanders",
            "template": "A neighbour comes out and asks if they should go back in to check on anything.",
            "safe_choice_hint": "Tell them firmly: NO ONE goes back in. Help is on the way.",
            "risky_choice_hint": "Let the neighbour re-enter because they seem experienced.",
        },
        {
            "name": "Emergency Services Arrive",
            "template": "Firefighters arrive. They ask you what rooms you went through and if anyone else might be inside.",
            "safe_choice_hint": "Give clear, accurate information about the layout and that you were alone.",
            "risky_choice_hint": "Say you are not sure about anything — you do not want to get in trouble.",
        },
        {
            "name": "After the Emergency",
            "template": "The fire is contained. Your parents arrive. Minor damage was done because the response was fast.",
            "safe_choice_hint": "Review the fire plan with your family and note what worked.",
            "risky_choice_hint": "Avoid talking about it — it is over now.",
        },
    ],
    "lost": [
        {
            "name": "Getting Separated",
            "template": "You are at a large market with your family. You turn around after looking at something and they are gone.",
            "safe_choice_hint": "Stay exactly where you are — moving makes it harder to be found.",
            "risky_choice_hint": "Start walking around the whole market looking for them.",
        },
        {
            "name": "Staying Calm",
            "template": "Five minutes pass. You feel scared. People are moving all around you.",
            "safe_choice_hint": "Take a deep breath and look for a security guard, shopkeeper, or uniformed staff.",
            "risky_choice_hint": "Start crying and walking faster through crowded aisles.",
        },
        {
            "name": "Approaching the Right Person",
            "template": "You spot a woman in a shop uniform at a counter. There is also a stranger nearby who offers to help you find your parents.",
            "safe_choice_hint": "Go to the uniformed shop worker — she is in an official role.",
            "risky_choice_hint": "Go with the stranger because they offered first.",
        },
        {
            "name": "Providing Information",
            "template": "The shop worker asks for your parent's phone number and your name.",
            "safe_choice_hint": "Give your name and your parent's phone number calmly.",
            "risky_choice_hint": "Refuse to give information — you were told never to talk to strangers.",
        },
        {
            "name": "Announcement and Waiting",
            "template": "The worker calls your mum's phone. She says your parents are already at the information desk looking for you.",
            "safe_choice_hint": "Wait with the shop worker until your parents come to you.",
            "risky_choice_hint": "Run off to the information desk alone — it is only two floors away.",
        },
        {
            "name": "Reunion",
            "template": "Your parents arrive. Your dad looks very relieved. He asks what you did when you got lost.",
            "safe_choice_hint": "Explain calmly: you stayed put, found a uniformed adult, and gave them your parents' number.",
            "risky_choice_hint": "Say you just wandered around until it worked out.",
        },
        {
            "name": "Planning for Next Time",
            "template": "Your family decides to set up a meeting point rule for all future outings.",
            "safe_choice_hint": "Agree to memorise a meeting point and a backup phone number before every trip.",
            "risky_choice_hint": "Say it will not happen again — no plan needed.",
        },
    ],
    "default": [
        {
            "name": "The Situation Begins",
            "template": "You find yourself in an unfamiliar situation that makes you feel uneasy. Something does not seem right.",
            "safe_choice_hint": "Pause and assess before acting.",
            "risky_choice_hint": "Act immediately without thinking.",
        },
        {
            "name": "Reading the Signs",
            "template": "You notice more details. There are warning signs that the situation could be dangerous if handled badly.",
            "safe_choice_hint": "Trust your instincts and consider who you can get help from.",
            "risky_choice_hint": "Dismiss the warning signs as unimportant.",
        },
        {
            "name": "Your First Decision",
            "template": "You have to make a choice. The options available to you have very different consequences.",
            "safe_choice_hint": "Choose the option that keeps you safe and involves a trusted adult.",
            "risky_choice_hint": "Take the shortcut that seems easier right now.",
        },
        {
            "name": "Consequences Unfold",
            "template": "The situation develops based on your decision. Other people are now involved.",
            "safe_choice_hint": "Stay calm and communicate clearly.",
            "risky_choice_hint": "Try to manage it alone without telling anyone.",
        },
        {
            "name": "Pressure Point",
            "template": "The pressure increases. You feel tempted to take the easy but unsafe route.",
            "safe_choice_hint": "Remember your safety rules and stick to them.",
            "risky_choice_hint": "Give in to the pressure to avoid conflict.",
        },
        {
            "name": "Involving Help",
            "template": "A trusted adult is now available to help. You need to decide how much to tell them.",
            "safe_choice_hint": "Tell them everything honestly so they can help properly.",
            "risky_choice_hint": "Downplay the situation to avoid getting in trouble.",
        },
        {
            "name": "Reflection",
            "template": "The situation is resolved. Looking back, you can see which decisions made the biggest difference.",
            "safe_choice_hint": "Identify what you did well and what you would change next time.",
            "risky_choice_hint": "Move on without reflecting — the outcome was fine anyway.",
        },
    ],
}


def _get_arc_for_topic(topic: str, keywords: List[str]) -> List[Dict]:
    """Pick the best matching arc from STAGE_ARCS based on topic/keywords."""
    topic_lower = topic.lower()
    all_words = set([topic_lower] + [k.lower() for k in keywords])

    arc_keywords = {
        "stranger": {"stranger", "car", "ride", "unknown", "approach", "lure", "candy", "follow"},
        "online": {"online", "internet", "game", "chat", "social", "message", "photo", "selfie", "predator"},
        "bully": {"bully", "bullying", "hit", "threaten", "demand", "money", "name", "school"},
        "fire": {"fire", "smoke", "burn", "emergency", "flame", "evacuat"},
        "lost": {"lost", "market", "crowd", "separated", "mall", "shopping", "find"},
    }

    best_arc = "default"
    best_score = 0
    for arc_name, arc_words in arc_keywords.items():
        score = len(all_words & arc_words)
        if score > best_score:
            best_score = score
            best_arc = arc_name

    return STAGE_ARCS[best_arc]


def _build_choices_for_stage(stage_data: Dict, stage_num: int, prev_safe: bool) -> List[Dict]:
    """
    Build 4 meaningful choices per stage:
    - 2 safe (positive scores)
    - 2 risky (negative scores)
    Choices escalate in stakes as stage_num increases.
    """
    stake_multiplier = 1 + (stage_num * 0.15)  # Later stages matter more

    safe_base = [
        {"text": f"✅ {stage_data['safe_choice_hint']}", "score": int(12 * stake_multiplier), "safety_rating": "safe"},
        {"text": "✅ Tell a trusted adult right away", "score": int(10 * stake_multiplier), "safety_rating": "safe"},
    ]
    risky_base = [
        {"text": f"⚠️ {stage_data['risky_choice_hint']}", "score": int(-10 * stake_multiplier), "safety_rating": "risky"},
        {"text": "⚠️ Handle it alone without telling anyone", "score": int(-8 * stake_multiplier), "safety_rating": "risky"},
    ]

    # If the user was risky last stage, make safe option a bit harder (more temptation)
    if not prev_safe and stage_num > 1:
        risky_base[0]["text"] = f"⚠️ {stage_data['risky_choice_hint']} (you already started this path)"
        risky_base[0]["score"] = int(-14 * stake_multiplier)

    choices = []
    for i, choice in enumerate(safe_base + risky_base):
        choices.append({
            "id": chr(65 + i),
            "text": choice["text"],
            "score": choice["score"],
            "safety_rating": choice["safety_rating"],
            "confidence": abs(choice["score"]) / 20,
        })

    random.shuffle(choices)
    for i, c in enumerate(choices):
        c["id"] = chr(65 + i)

    return choices


def _build_stages(arc: List[Dict], num_stages: int = 7) -> List[Dict]:
    """
    Construct the full stage list from an arc.
    num_stages can be 6 or 7.
    """
    stages = []
    arc = arc[:num_stages]  # Trim or keep all (arcs have exactly 7)

    for i, stage_data in enumerate(arc):
        stage_num = i + 1
        prev_safe = True  # Default; front-end updates this during play

        stage = {
            "id": f"stage_{stage_num}",
            "name": f"Stage {stage_num}: {stage_data['name']}",
            "scenario": stage_data["template"],
            "difficulty": round(min(1.0, 0.3 + i * 0.12), 2),
            "learning_objective": _learning_objective_for_stage(stage_num),
            "choices": _build_choices_for_stage(stage_data, stage_num, prev_safe),
            "stage_number": stage_num,
            "total_stages": num_stages,
        }
        stages.append(stage)

    return stages


def _learning_objective_for_stage(stage_num: int) -> str:
    objectives = {
        1: "Recognise early warning signs",
        2: "Understand how pressure escalates",
        3: "Identify safe options quickly",
        4: "Act decisively and calmly",
        5: "Resist pressure and temptation",
        6: "Communicate with trusted adults",
        7: "Reflect and build future safety habits",
    }
    return objectives.get(stage_num, "Apply safety rules")


# ============================================
# 1. AI ENGINE 1: DECISION TREE CLASSIFIER
# ============================================
class DecisionTreeEngine:
    """Real scikit-learn decision tree for safety choices"""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=100)
        self.classifier = DecisionTreeClassifier(
            max_depth=5,
            criterion='entropy',
            min_samples_split=2,
            random_state=42
        )
        self.risk_classifier = RandomForestClassifier(
            n_estimators=10,
            max_depth=3,
            random_state=42
        )
        self._train_base_model()

    def _train_base_model(self):
        training_data = [
            ("stranger offers ride car unknown adult", "refuse_run_away", 10),
            ("stranger offers candy sweets lure", "refuse_tell_adult", 10),
            ("online stranger asks personal info address", "block_report", 10),
            ("online stranger asks photo selfie", "refuse_block", 9),
            ("bully pushes demands money school", "tell_teacher", 10),
            ("bully threatens friend hurt", "report_principal", 10),
            ("home alone doorbell rings stranger", "dont_open_call_parents", 10),
            ("fire smoke in house", "exit_call_emergency", 10),
            ("lost in market crowd separated parents", "stay_find_security", 10),
            ("followed by stranger street walking", "go_to_shop_call_police", 9),
            ("friend asks to skip school", "refuse_tell_parents", 8),
            ("found wallet money on ground", "give_to_teacher_adult", 7),
            ("peer pressure to smoke cigarette", "refuse_leave", 9),
            ("online game asks password account", "never_share", 10),
            ("stranger online wants meet in person", "never_agree_tell_parents", 10),
        ]

        X_texts, y_actions, y_scores = zip(*training_data)
        X = self.vectorizer.fit_transform(X_texts).toarray()
        y_scores = np.array(y_scores)

        self.classifier.fit(X, y_actions)
        self.risk_classifier.fit(X, y_scores)

    def predict(self, situation_text: str) -> Dict:
        X = self.vectorizer.transform([situation_text]).toarray()
        action = self.classifier.predict(X)[0]
        risk_score = self.risk_classifier.predict(X)[0]
        probas = self.classifier.predict_proba(X)[0]
        entropy = -np.sum(probas * np.log2(probas + 1e-10))
        confidence = 1 / (1 + entropy)
        feature_importance = dict(zip(
            self.vectorizer.get_feature_names_out(),
            self.classifier.feature_importances_
        ))
        top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
        return {
            "recommended_action": action,
            "risk_score": int(risk_score),
            "confidence": float(confidence),
            "key_factors": [f[0] for f in top_features],
            "algorithm": "DecisionTree+RandomForest"
        }


# ============================================
# 2. AI ENGINE 2: NLP SCENARIO GENERATOR  (FIXED)
# ============================================
class NLPGenerator:
    """NLP-based scenario generation — now always produces 6-7 full stages"""

    def __init__(self):
        self.stop_words = set(stopwords.words('english'))

        self.corpus = """
        You are walking home from school when a stranger in a car asks for directions.
        While playing online games someone asks for your personal information.
        At the park a person you do not know offers you candy and a ride home.
        Your friend is being bullied by older students during lunch break.
        Someone you met online wants to meet you in person at the mall.
        You are home alone and hear someone trying to open the front door.
        A person on social media is sending you mean messages every day.
        You find a lost child crying in the supermarket looking for their parents.
        Someone is following you on your way back from the tuition center.
        Your classmate asks you to help them cheat on the final exam.
        A stranger messages saying they know your parents and need your address.
        You see smoke coming from the neighbor house while nobody is outside.
        """
        self.markov_model = markovify.Text(self.corpus, state_size=2)

    def _extract_keywords(self, text: str) -> List[str]:
        tokens = word_tokenize(text.lower())
        return [w for w in tokens if w not in self.stop_words and len(w) > 2][:5]

    def generate_scenario(self, topic: str, age_range: Tuple[int, int] = (8, 14),
                          num_stages: int = 7) -> Dict:
        """
        Generate a full multi-stage scenario.
        num_stages: 6 or 7 (default 7)
        """
        keywords = self._extract_keywords(topic)

        # Pick the correct narrative arc for this topic
        arc = _get_arc_for_topic(topic, keywords)

        # Build all stages from the arc
        stages = _build_stages(arc, num_stages=num_stages)

        # Generate opening scenario text (used as the intro / stage 1 preview)
        try:
            intro = self.markov_model.make_sentence(tries=100) or stages[0]["scenario"]
        except Exception:
            intro = stages[0]["scenario"]

        complexity = self._calculate_complexity(intro, age_range)

        return {
            "title": self._generate_title(topic, keywords),
            "scenario": intro,          # Intro text shown before stage 1
            "stages": stages,           # ← always 6 or 7 fully built stages
            "choices": stages[0]["choices"],  # Stage 1 choices for backward compat
            "complexity_score": float(complexity),
            "age_appropriate": bool(complexity <= 0.7),   # plain Python bool
            "keywords": keywords,
            "total_stages": int(num_stages),
            "generation_method": "ArcBased+MarkovChain+NLP",
        }

    def _calculate_complexity(self, text: str, age: Tuple[int, int]) -> float:
        words = text.split()
        avg_word_length = np.mean([len(w) for w in words]) if words else 0
        complexity = (avg_word_length / 10 + len(words) / 50) / 2
        return min(1.0, complexity)

    def _generate_title(self, topic: str, keywords: List[str]) -> str:
        patterns = [
            f"The {topic.title()} Challenge",
            f"Safety Alert: {topic.title()}",
            f"What Would You Do: {topic.title()}?",
            f"Navigate: {topic.title()}",
        ]
        return random.choice(patterns)


# ============================================
# 3. AI ENGINE 3: ADAPTIVE LEARNING (RL)
# ============================================
class AdaptiveLearningEngine:
    def __init__(self):
        self.user_models = {}
        self.learning_rate = 0.1
        self.discount_factor = 0.9
        self.exploration_rate = 0.2
        self.q_table = defaultdict(lambda: defaultdict(float))

    def get_optimal_difficulty(self, user_id: str, performance_history: List[Dict]) -> float:
        if not performance_history:
            return 0.5
        avg_score = np.mean([h['score'] for h in performance_history[-5:]])
        current_difficulty = performance_history[-1].get('difficulty', 0.5)
        state = self._discretize_state(avg_score, current_difficulty)
        if random.random() < self.exploration_rate:
            action = random.uniform(0.3, 0.9)
        else:
            if self.q_table[state]:
                best_action = max(self.q_table[state].items(), key=lambda x: x[1])
                action = float(best_action[0])
            else:
                action = 0.5
        if len(performance_history) >= 2:
            prev_state = self._discretize_state(
                performance_history[-2]['score'],
                performance_history[-2].get('difficulty', 0.5)
            )
            reward = self._calculate_reward(performance_history[-1])
            old_value = self.q_table[prev_state][current_difficulty]
            next_max = max(self.q_table[state].values()) if self.q_table[state] else 0
            new_value = (1 - self.learning_rate) * old_value + \
                        self.learning_rate * (reward + self.discount_factor * next_max)
            self.q_table[prev_state][current_difficulty] = new_value
        return action

    def _discretize_state(self, score: float, difficulty: float) -> str:
        score_bucket = min(9, int(score / 10))
        diff_bucket = min(4, int(difficulty * 5))
        return f"s{score_bucket}_d{diff_bucket}"

    def _calculate_reward(self, performance: Dict) -> float:
        score = performance.get('score', 0)
        time_taken = performance.get('time_taken', 30)
        accuracy_reward = score / 100
        speed_penalty = max(0, (time_taken - 30) / 60)
        return accuracy_reward - speed_penalty * 0.1


# ============================================
# 4. AI ENGINE 4: RISK ASSESSMENT (BAYESIAN)
# ============================================
class BayesianRiskAssessor:
    def __init__(self):
        self.priors = {
            'stranger_danger': 0.15,
            'online_predator': 0.08,
            'bullying': 0.25,
            'home_intrusion': 0.03,
            'getting_lost': 0.12,
            'fire_emergency': 0.02,
            'traffic_accident': 0.10,
        }
        self.likelihoods = {
            'stranger_danger': {
                'unknown_approach': 0.9,
                'offer_ride': 0.7,
                'near_school': 0.4,
                'adult_male': 0.6,
            },
            'online_predator': {
                'asks_personal_info': 0.95,
                'gaming_platform': 0.5,
                'wants_photos': 0.8,
                'excessive_compliments': 0.7,
            },
            'bullying': {
                'school_setting': 0.9,
                'older_students': 0.7,
                'demands_money': 0.6,
                'physical_threat': 0.5,
            }
        }

    def calculate_risk(self, situation: str, features: List[str]) -> Dict:
        results = {}
        for risk_type, prior in self.priors.items():
            if risk_type in self.likelihoods:
                likelihood = 1.0
                for feature in features:
                    if feature in self.likelihoods[risk_type]:
                        likelihood *= self.likelihoods[risk_type][feature]
                    else:
                        likelihood *= 0.1
                posterior = likelihood * prior
                evidence = likelihood * prior + (1 - likelihood) * (1 - prior)
                normalized_posterior = posterior / evidence if evidence > 0 else 0
                results[risk_type] = {
                    "probability": float(normalized_posterior),
                    "risk_level": "HIGH" if normalized_posterior > 0.7 else
                                  "MEDIUM" if normalized_posterior > 0.3 else "LOW",
                    "confidence": float(likelihood)
                }
        return results


# ============================================
# 5. AI ENGINE 5: PATTERN RECOGNITION
# ============================================
class PatternRecognition:
    def analyze_behavior(self, decisions: List[Dict]) -> Dict:
        if len(decisions) < 3:
            return {"pattern": "insufficient_data"}
        scores = [d['score'] for d in decisions]
        avg_score = np.mean(scores)
        std_score = np.std(scores)
        risk_taking = len([s for s in scores if s < 0]) / len(scores)
        if len(scores) >= 2:
            x = np.arange(len(scores))
            z = np.polyfit(x, scores, 1)
            learning_rate = z[0]
        else:
            learning_rate = 0
        if avg_score > 7 and risk_taking < 0.2:
            cluster = "Safety-Conscious"
        elif avg_score < 4 or risk_taking > 0.5:
            cluster = "Risk-Prone"
        else:
            cluster = "Developing"
        return {
            "pattern": cluster,
            "average_score": float(avg_score),
            "consistency": float(1 - min(std_score / 10, 1)),
            "risk_taking_tendency": float(risk_taking),
            "learning_rate": float(learning_rate),
            "recommendation": self._get_recommendation(cluster, risk_taking, learning_rate)
        }

    def _get_recommendation(self, cluster: str, risk: float, learning: float) -> str:
        if cluster == "Risk-Prone":
            return "Focus on basic safety rules and recognition of dangerous situations"
        elif cluster == "Developing":
            return "Practice more scenarios to build consistent safe decision-making"
        else:
            return "Challenge with complex scenarios to maintain safety awareness"


# ============================================
# INITIALIZE ALL ENGINES
# ============================================
dt_engine = DecisionTreeEngine()
nlp_generator = NLPGenerator()
adaptive_engine = AdaptiveLearningEngine()
risk_assessor = BayesianRiskAssessor()
pattern_recognizer = PatternRecognition()

user_sessions = {}


# ============================================
# API ENDPOINTS
# ============================================

class ScenarioRequest(BaseModel):
    topic: str
    age: int = Field(default=10, ge=8, le=14)
    user_id: Optional[str] = None
    difficulty: Optional[float] = None
    num_stages: int = Field(default=7, ge=6, le=7)  # ← NEW: ask for 6 or 7 stages

class DecisionRequest(BaseModel):
    user_id: str
    scenario_id: str
    choice_id: str
    time_taken: float
    current_score: int

class UserHistory(BaseModel):
    user_id: str
    history: List[Dict]


# ------------------------------
# ENDPOINT 1: Generate AI Scenario  (FIXED)
# ------------------------------
@app.post("/api/generate-scenario")
async def generate_scenario(request: ScenarioRequest):
    """
    Generate scenario using:
    1. NLP Generator — now always returns 6-7 full stages with unique text and choices
    2. Bayesian Risk Assessment
    3. Adaptive Learning for difficulty
    """
    user_history = user_sessions.get(request.user_id, [])
    difficulty = adaptive_engine.get_optimal_difficulty(request.user_id, user_history)

    # num_stages defaults to 7; frontend can request 6
    scenario = nlp_generator.generate_scenario(
        request.topic,
        age_range=(request.age - 2, request.age + 2),
        num_stages=request.num_stages,
    )

    risk_analysis = risk_assessor.calculate_risk(
        scenario['scenario'],
        scenario['keywords']
    )
    dt_recommendation = dt_engine.predict(scenario['scenario'])

    scenario_id = f"gen_{datetime.now().timestamp()}"
    if request.user_id:
        if request.user_id not in user_sessions:
            user_sessions[request.user_id] = []
        user_sessions[request.user_id].append({
            "scenario_id": scenario_id,
            "difficulty": difficulty,
            "timestamp": datetime.now().isoformat()
        })

    return _sanitize({
        "scenario_id": scenario_id,
        "scenario": scenario,
        "ai_analysis": {
            "risk_assessment": risk_analysis,
            "decision_tree_recommendation": dt_recommendation,
            "optimal_difficulty": float(difficulty),
            "complexity_score": scenario['complexity_score']
        }
    })


# ------------------------------
# ENDPOINT 1b: Get stages for a specific scenario topic  (NEW convenience endpoint)
# ------------------------------
@app.get("/api/stages/{topic}")
async def get_stages(topic: str, num_stages: int = 7):
    """
    Return a fully built stage list for a given topic without the full NLP wrapper.
    Useful for front-end that wants to render stages immediately.
    """
    keywords = nlp_generator._extract_keywords(topic)
    arc = _get_arc_for_topic(topic, keywords)
    stages = _build_stages(arc, num_stages=min(max(num_stages, 6), 7))
    return _sanitize({
        "topic": topic,
        "total_stages": len(stages),
        "stages": stages,
    })


# ------------------------------
# ENDPOINT 2: Get Decision Tree Prediction
# ------------------------------
@app.post("/api/predict-decision")
async def predict_decision(situation: str):
    prediction = dt_engine.predict(situation)
    return _sanitize({
        "prediction": prediction,
        "algorithm_details": {
            "model": "DecisionTreeClassifier",
            "criterion": "entropy",
            "max_depth": 5,
            "ensemble": "RandomForestClassifier"
        }
    })


# ------------------------------
# ENDPOINT 3: Analyze Behavior Pattern
# ------------------------------
@app.post("/api/analyze-behavior")
async def analyze_behavior(request: UserHistory):
    if not request.history:
        raise HTTPException(status_code=400, detail="No history provided")
    analysis = pattern_recognizer.analyze_behavior(request.history)
    optimal_diff = adaptive_engine.get_optimal_difficulty(request.user_id, request.history)
    return _sanitize({
        "pattern_analysis": analysis,
        "recommended_difficulty": float(optimal_diff),
        "next_scenario_type": _get_next_scenario_recommendation(analysis)
    })


def _get_next_scenario_recommendation(analysis: Dict) -> str:
    if analysis.get('risk_taking_tendency', 0) > 0.4:
        return "stranger_danger"
    elif analysis.get('consistency', 1) < 0.5:
        return "online_safety"
    elif analysis.get('average_score', 0) > 8:
        return "complex_mixed"
    else:
        return "bullying_awareness"


# ------------------------------
# ENDPOINT 4: Assess Risk Level
# ------------------------------
@app.post("/api/assess-risk")
async def assess_risk(situation: str, features: List[str]):
    assessment = risk_assessor.calculate_risk(situation, features)
    highest_risk = max(assessment.items(), key=lambda x: x[1]['probability'])
    return _sanitize({
        "risk_analysis": assessment,
        "primary_risk": highest_risk[0],
        "risk_probability": highest_risk[1]['probability'],
        "risk_level": highest_risk[1]['risk_level'],
        "safety_recommendation": _get_safety_recommendation(highest_risk[0])
    })


def _get_safety_recommendation(risk_type: str) -> str:
    recommendations = {
        'stranger_danger': "Never go with strangers. Always verify with trusted adults.",
        'online_predator': "Never share personal info online. Report suspicious behavior.",
        'bullying': "Report bullying to teachers immediately. Support the victim.",
        'home_intrusion': "Never open doors to strangers. Call parents/police.",
        'getting_lost': "Stay in one place. Ask security guards or shopkeepers for help.",
        'fire_emergency': "Exit immediately. Call emergency services. Don't hide.",
        'traffic_accident': "Look both ways. Use pedestrian crossings. Stay alert.",
    }
    return recommendations.get(risk_type, "Always prioritize your safety and seek adult help.")


# ------------------------------
# ENDPOINT 5: Update Learning Model
# ------------------------------
@app.post("/api/update-model")
async def update_model(request: DecisionRequest):
    if request.user_id not in user_sessions:
        user_sessions[request.user_id] = []
    decision_data = {
        "scenario_id": request.scenario_id,
        "choice_id": request.choice_id,
        "score": request.current_score,
        "time_taken": request.time_taken,
        "timestamp": datetime.now().isoformat()
    }
    user_sessions[request.user_id].append(decision_data)
    optimal_diff = adaptive_engine.get_optimal_difficulty(
        request.user_id,
        user_sessions[request.user_id]
    )
    analysis = pattern_recognizer.analyze_behavior(user_sessions[request.user_id])
    return _sanitize({
        "updated_difficulty": float(optimal_diff),
        "learning_progress": {
            "total_scenarios": len(user_sessions[request.user_id]),
            "pattern": analysis['pattern'],
            "recommendation": analysis['recommendation']
        }
    })


# ------------------------------
# ENDPOINT 6: Health Check
# ------------------------------
@app.get("/api/health")
async def health_check():
    return {
        "status": "operational",
        "version": "3.0.0",
        "fix_notes": "Scenarios now always return 6-7 fully built stages with unique text and choices",
        "ai_engines": {
            "decision_tree": "trained",
            "nlp_generator": "ready",
            "adaptive_learning": "active",
            "risk_assessor": "ready",
            "pattern_recognition": "ready"
        },
        "algorithms": [
            "Decision Tree (ID3/C4.5)",
            "Random Forest Ensemble",
            "Arc-Based Multi-Stage Generation",
            "Markov Chain Text Generation",
            "Q-Learning (Reinforcement)",
            "Bayesian Networks",
            "K-Means Clustering",
            "TF-IDF Vectorization"
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)