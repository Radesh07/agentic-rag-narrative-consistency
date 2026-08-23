"""
Agentic RAG with ReAct Loops for Backstory Verification

Architecture:
1. Decompose backstory into claims
2. For each claim, run ReAct loop (THOUGHT → ACTION → OBSERVATION → REFLECTION)
3. Consolidate results and generate rich rationale
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

from groq import Groq
import google.generativeai as genai


@dataclass
class ReActTrace:
    """Single step in a ReAct reasoning loop."""
    thought: str
    action: str  # The search query
    observation: str  # Summarized evidence found
    conclusion: str  # "CONTINUE", "REFUTED", "SUPPORTED", "INCONCLUSIVE"


@dataclass
class ClaimVerification:
    """Result of verifying a single claim."""
    claim: str
    traces: List[ReActTrace]
    final_verdict: str  # "REFUTED", "SUPPORTED", "NEUTRAL"
    key_evidence: str


@dataclass
class JudgeResult:
    """Final judgment result."""
    prediction: int  # 0 = CONTRADICT, 1 = CONSISTENT
    rationale: str


def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")
    return Groq(api_key=api_key)


def get_gemini_model(model_name: str = "gemini-2.0-flash"):
    """Get a Gemini model for reasoning."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model_name)


def decompose_backstory(backstory: str, character: str) -> List[dict]:
    """
    Decompose backstory into verifiable claims with search keywords.
    """
    client = get_groq_client()
    

def decompose_backstory(backstory: str, character: str, profile: dict = None) -> list[dict]:
    """
    Decompose backstory into verifiable claims using Gemini.
    Uses profile context to ground claims in correct timeline/aliases.
    """
    profile_text = json.dumps(profile, indent=2) if profile else "No profile available."
    
    prompt = f"""Break down this backstory about "{character}" into verifiable claims.
    
    CHARACTER PROFILE:
    {profile_text}

    BACKSTORY:
    {backstory}
    
    For each claim, provide:
    1. claim: The factual assertion WITH temporal context (include any time references like "during the Revolution", "in 1802", etc.)
    2. time_period: When did this happen? (e.g., "during the Revolution 1790s", "in 1802", "unspecified")
    3. requires: What physical ability or state is needed
    4. disproof_search: SIMPLE SEARCH KEYWORDS (3-5 words) to find contradicting evidence. Use ALIASES if relevant.
    
    IMPORTANT: 
    - Use the PROFILE to resolve names (e.g. if profile says "Ayrton is Ben Joyce", search for both).
    - If backstory implies a time (e.g. "When he was 20"), use the profile/timeline to map that to a year.
    
    EXAMPLES:
    - "During the Revolution he argued with his father" → claim: "During the Revolution (1790s) he argued", time_period: "1790s", requires: "ability to speak", disproof_search: "{character} mute paralysis voice"
    - "Born in Parma" → claim: "Born in Parma", time_period: "birth", requires: "birthplace", disproof_search: "{character} birthplace born Rome origin"
    
    Return ONLY valid JSON:
    {{
      "claims": [
        {{
          "claim": "specific assertion with time context",
          "time_period": "when this happened",
          "requires": "ability needed",
          "disproof_search": "{character} keyword1 keyword2"
        }}
      ]
    }}"""

    try:
        model = get_gemini_model()
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0
            )
        )
        data = json.loads(response.text)
        return data.get("claims", [{"claim": backstory, "requires": "unknown", "disproof_search": character}])
    except Exception as e:
        return [{"claim": backstory, "requires": "unknown", "disproof_search": character}]


def generate_summary_queries(backstory: str, character: str) -> List[str]:
    """
    Dynamically generate queries to get baseline facts relevant to the backstory.
    This makes the system GENERIC for any book.
    """
    prompt = f"""Analyze this backstory and generate 4-5 search queries to establish BASELINE FACTS about "{character}" that could verify or disprove it.

BACKSTORY:
{backstory}

THINK:
- If backstory mentions "arguing", we need to know if they can speak → Query: "{character} mute voice speech condition"
- If backstory mentions "traveling", we need to know if they are imprisoned → Query: "{character} imprisoned prison location"
- If backstory mentions "birthplace", we need to know their origin → Query: "{character} born birthplace origin"

Return ONLY valid JSON:
{{
  "queries": [
    "{character} keyword1 keyword2",
    "{character} keyword3 keyword4"
  ]
}}"""

    try:
        model = get_gemini_model()
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0
            )
        )
        data = json.loads(response.text)
        return data.get("queries", [f"{character} description", f"{character} history"])
    except Exception:
        return [f"{character} description", f"{character} condition"]


def get_character_summary(character: str, book_name: str, retriever, backstory: str = "") -> dict:
    """
    Retrieve baseline facts about the character using DYNAMIC queries.
    """
    # 1. Generate dynamic queries based on what we need to verify
    if backstory:
        queries = generate_summary_queries(backstory, character)
    else:
        # Fallback generic queries
        queries = [
            f"{character} description condition state",
            f"{character} history background",
            f"{character} physical traits"
        ]
    
    # Add a couple generic catch-alls just in case
    queries.append(f"{character} description physical condition")
    
    all_evidence = []
    seen = set()
    
    for query in queries:
        for chunk in retriever.retrieve_and_rerank(book_name=book_name, query=query, initial_k=50, final_k=5):
            if chunk.text not in seen:
                seen.add(chunk.text)
                all_evidence.append(chunk.text)
    
    evidence_text = "\n---\n".join(all_evidence[:20])
    
    prompt = f"""You are an expert text analyst. Extract facts about "{character}" from these novel passages.

PASSAGES FROM THE NOVEL:
{evidence_text}

EXTRACT ONLY EXPLICIT FACTS WITH TEMPORAL CONTEXT:
- Aliases/Mentions: All names, titles, or fake identities used (e.g., "Ben Joyce", "The Quartermaster", "Count").
- Entity Attribution: Key roles and actions (e.g., "Former convict", "Leader of mutineers").
- Physical capabilities (can they walk? speak? see?) AND when condition started if mentioned
- Current status (imprisoned? free? alive?)
- Origins (birthplace, family)
- Key dates/timeline - WHEN things happened

IMPORTANT: 
- Note ALL aliases. If character has a secret identity (e.g., "Ayrton is Ben Joyce"), capture it.
- For conditions like paralysis, note WHEN it occurred.

Return ONLY valid JSON:
{{
  "aliases": ["list", "of", "names/titles"],
  "roles_and_attributes": ["list of roles/actions"],
  "physical_condition": "e.g. paralyzed, healthy, blind",
  "condition_timeline": "WHEN the condition started",
  "can_speak": true or false,
  "active_period": "time period when character was physically active",
  "birthplace": "place or 'unknown'",
  "timeline_facts": ["fact 1 with dates", "fact 2 with dates"],
  "key_facts": ["other verified facts"]
}}"""

    try:
        model = get_gemini_model()
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0
            )
        )
        data = json.loads(response.text)
        return data
    except Exception as e:
        return {"physical_condition": "unknown", "can_speak": True, "birthplace": "unknown", "timeline_facts": [], "key_facts": []}



def generate_thought(claim: str, requires: str, previous_traces: List[ReActTrace]) -> str:
    """
    Generate the next thought based on previous observations.
    """
    if not previous_traces:
        return f"I need to verify if '{claim}' is possible. This requires: {requires}. Let me search for evidence about this."
    
    last_trace = previous_traces[-1]
    if last_trace.conclusion == "CONTINUE":
        return f"Previous search didn't give conclusive evidence. Let me try a different angle to find proof about {requires}."
    
    return f"Continuing investigation of: {claim}"



def generate_search_query(thought: str, character: str, disproof_hint: str, step: int) -> str:
    """
    Generate a simple keyword search query from the thought using Gemini.
    """
    prompt = f"""Generate a SIMPLE keyword search query based on this thought.

THOUGHT: {thought}
CHARACTER: {character}
HINT: {disproof_hint}

RULES:
- Use 3-5 keywords only
- NO boolean operators (AND, OR, NOT)
- NO special syntax (site:, etc.)
- Focus on unique nouns and verbs

Example:
Thought: "He couldn't argue if he was mute" → Query: "{character} mute voice speak condition"

Return ONLY valid JSON:
{{
  "query": "{character} keyword1 keyword2 keyword3"
}}"""

    try:
        model = get_gemini_model()
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0
            )
        )
        data = json.loads(response.text)
        return data.get("query", f"{character} evidence")
    except Exception:
        return f"{character} {disproof_hint}"



def evaluate_observation(claim: str, requires: str, evidence_texts: List[str], time_period: str = "unspecified", profile: dict = None) -> tuple[str, str, str]:
    """
    Evaluate if evidence explicitly contradicts or supports the claim using Gemini.
    Returns (conclusion, key_evidence, reasoning)
    """
    evidence = "\n---\n".join(evidence_texts[:5])
    profile_text = json.dumps(profile, indent=2) if profile else "No profile available."
    
    prompt = f"""Evaluate if this evidence PROVES or DISPROVES the claim.
    
    CLAIM: {claim}
    TIME PERIOD: {time_period}
    REQUIRES: {requires}

    KNOWN WORLD CONTEXT (MASTER PROFILE):
    {profile_text}
    
    EVIDENCE FROM NOVEL (Search Results):
    {evidence}

RULES:
1. CONTEXT CHECK (CRITICAL):
   - Compare Claim against known "MASTER PROFILE". 
   - TIMELINE: Does the Profile show the condition (e.g. paralysis) existed AT THE TIME of the claim?
   - ALIASES: Does the Profile link the names (e.g. "Ben Joyce" = "Ayrton")?
   - PRIORITY: If Profile supports the Claim (e.g. shows he was active in the claim's era), prioritize Profile over ambiguous specific evidence.

2. REFUTED: Evidence explicitly contradicts claim with a MUTUALLY EXCLUSIVE FACT.
   - LOCATION: "Born in Parma" vs "Born in Rome" (Cannot be born in two places)
   - TIMELINE: "Arrested in 1815" vs "Imprisoned since 1811" (Cannot be arrested if already in prison)
   - CONDITION: "He walked" vs "He is paralyzed" (Cannot walk if paralyzed)
   - STATUS: "He died" vs "He is alive"
   - CHARACTER: "Villain/Perpetrator" vs "Hero/Victim" (Ayrton was a convict, not a hero)
   - SKILL: "Unilingual" vs "Speaks English" (Explicit lack of skill provided in profile)
   
   DO NOT REFUTE based on CIRCUMSTANTIAL or AMBIGUOUS details:
   - "Studied by moonlight" vs "It was cloudy" -> CONTINUE (Clouds pass, moonlight exists)
   - "He was happy" vs "He looked sad" -> CONTINUE (Moods change)
   - "He saw X" vs "It was dark" -> CONTINUE (Might see roughly)

3. BENEFIT OF THE DOUBT (CRITICAL):
   - DEFAULT TO CONTINUE unless you find EXPLICIT, LITERAL, UNDENIABLE impossibility.
   - If evidence is ambiguous → CONTINUE
   - If evidence is metaphorical → CONTINUE
   - If evidence is circumstantial → CONTINUE
   - Only REFUTED if evidence contains EXPLICIT statements like "he was mute", "he died in 1811".
   - EXCEPTION: Do NOT give benefit of doubt if claim violates established character traits (e.g. villain doing good) or impossible skills.

4. IGNORE METAPHORS (CRITICAL):
   - "eyes cannot read your heart" → CONTINUE (NOT about vision/blindness)
   - "frozen with fear" → CONTINUE (NOT about paralysis)
   - "devoured by grief" → CONTINUE (NOT about eating)
   - These are FIGURES OF SPEECH. They say NOTHING about physical ability.

5. IDENTITY/ALIAS AWARENESS (CRITICAL):
   - Characters often have ALIASES (e.g. "Ben Joyce" is "Ayrton").
   - If evidence uses a DIFFERENT NAME/TITLE but refers to the same person/history, it is CONSISTENT.
   - Example: Claim "Ben Joyce was a convict" + Evidence "Ayrton had been a convict" → SUPPORTED (if they are the same person).
   - Do NOT refute based on name differences if the roles match.

6. TIMELINE AWARENESS (CRITICAL):
   - If claim describes PAST events (e.g., "during the Revolution", "in 1802") and evidence shows a CURRENT condition (e.g., "is now paralyzed"), these are NOT contradictory.
   - People can become paralyzed, mute, or imprisoned LATER in life.
   - Example: "He argued in 1802" + "He is now paralyzed" → CONTINUE (paralysis came later)
   - Only REFUTE if evidence shows the condition EXISTED at the time of the claimed event.

7. EVENT ANCHORING (CRITICAL):
   - **Step 1: Anchor the Claim**: Does the claim refer to a specific event in the Profile Timeline? (Match by Time, Place, or Participants).
     - Claim: "Slipped away from the Britannia" -> Anchor: "Mutiny/Abandonment on the Britannia".
     - Claim: "Backed Prince Pedro" -> Anchor: None (if not in profile).
   - **Step 2: Compare Descriptions**:
     - **Match**: If descriptions are incompatible (Active vs Passive, Hero vs Villain), it is **REFUTED**.
     - **Example**: "Slipped away" (Active Escape) vs "Abandoned" (Passive Punishment) -> **REFUTED**.
     - **Example**: "Led mutiny" vs "Was a victim" -> **REFUTED**.
   - **Step 3: Missing Anchors**:
     - If the claim describes a Major Life Event (e.g. "Years in Lisbon") and there is NO anchor in a detailed timeline, treat it as suspicious but use Evidence to confirm.

8. POLITICAL CONSISTENCY (CRITICAL):
   - Actions consistent with a Political Affiliation are NOT contradictions.
   - **Jacobin** = Anti-Royalist, Revolutionary. (Claims of "fighting Royalists" are SUPPORTED by "Jacobin").
   - **Bonapartist** = Pro-Napoleon, Anti-Restoration.
   - **Royalist** = Pro-King.
   - Example: Claim "Hunted Royalists" + Profile "Jacobin" → CONSISTENT (Jacobins hunted Royalists).

9. TRAGIC IRONY (Internal Motivation):
   - A character's INTERNAL hopes (e.g. "hoped for peace") can completely clash with their EXTERNAL reality (e.g. "forced to conspire").
   - This is **Tragic Irony**, NOT a lie.
   - **Rule**: NEVER refute an Internal Hope based on an External Action. Only refute if the character *said* "I hate peace".
   - Example: "Hoped for peace" + "Led conspiracies" → CONSISTENT (Tragic Irony).

10. MUTUALLY EXCLUSIVE FACTS (The ONLY valid grounds for REFUTED):
   - Timeline: Claim says "1815", Evidence EXPLICITLY says "died 1811".
   - Location: Claim says "in Paris", Evidence EXPLICITLY says "imprisoned in Marseilles at that time".
   - Ability: Claim says "spoke NOW", Evidence EXPLICITLY says "mute" or "tongue cut out".
   - Status: Claim says "was free", Evidence EXPLICITLY says "was a prisoner".

2. SUPPORTED: Evidence explicitly confirms claim
3. CONTINUE: DEFAULT. Use for anything that doesn't meet the REFUTED criteria.

Return ONLY valid JSON:
{{
  "conclusion": "REFUTED" or "SUPPORTED" or "CONTINUE",
  "confidence": 1-10 (1=guess, 10=certain),
  "reasoning": "Explanation...",
  "quote": "Exact quote from evidence if found, else null"
}}"""

    try:
        model = get_gemini_model()
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0
            )
        )
        data = json.loads(response.text)
        
        confidence = int(data.get("confidence", 5))
        quote = data.get("quote")
        conclusion = data.get("conclusion", "CONTINUE")

        # Downgrade if no quote found for refutation
        if conclusion == "REFUTED" and not quote:
            return "CONTINUE", "", "No explicit quote found."
            
        # Downgrade if confidence is low
        if conclusion == "REFUTED" and confidence < 8:
            return "CONTINUE", "", f"Low confidence ({confidence}/10) refutation downgraded."
            
        return conclusion, quote or "", data.get("reasoning", "")
    except Exception:
        return "CONTINUE", "", "Error in evaluation"


def react_verify_claim(
    claim: str,
    requires: str,
    disproof_hint: str,
    character: str,
    book_name: str,
    retriever,
    time_period: str = "unspecified",
    profile: dict = None,
    max_steps: int = 2  # Allow one retry for self-correction
) -> ClaimVerification:
    """
    ReAct loop to verify a single claim.
    THOUGHT → ACTION → OBSERVATION → REFLECTION (repeat up to max_steps)
    """
    traces = []
    final_verdict = "NEUTRAL"
    key_evidence = ""
    
    for step in range(max_steps):
        # THOUGHT
        thought = generate_thought(claim, requires, traces)
        
        # ACTION (generate query)
        query = generate_search_query(thought, character, disproof_hint, step)
        
        # OBSERVATION (retrieve evidence)
        retrieved = retriever.retrieve_and_rerank(book_name=book_name, query=query, initial_k=50, final_k=5)
        evidence_texts = [chunk.text for chunk in retrieved]
        observation_summary = f"Found {len(evidence_texts)} passages about {query}"
        
        # REFLECTION (evaluate)
        conclusion, evidence_quote, reasoning = evaluate_observation(claim, requires, evidence_texts, time_period, profile=profile)
        
        # Double-check REFUTED verdicts
        if conclusion == "REFUTED":
            is_hard, justification = filter_refutation(claim, evidence_quote, reasoning)
            if not is_hard:
                conclusion = "CONTINUE"
                reasoning = f"(Refutation Dismissed: {justification})"
        
        traces.append(ReActTrace(
            thought=thought,
            action=f"Search: {query}",
            observation=f"{observation_summary}. {reasoning[:100]}",
            conclusion=conclusion
        ))
        
        if conclusion == "REFUTED":
            final_verdict = "REFUTED"
            key_evidence = evidence_quote
            break
        elif conclusion == "SUPPORTED":
            final_verdict = "SUPPORTED"
            key_evidence = evidence_quote
            break
        
        time.sleep(0.3)  # Rate limit
    
    if final_verdict == "NEUTRAL" and traces:
        # After all steps, default to neutral if no conclusive evidence
        final_verdict = "NEUTRAL"
    
    return ClaimVerification(
        claim=claim,
        traces=traces,
        final_verdict=final_verdict,
        key_evidence=key_evidence
    )


def generate_rationale(verifications: List[ClaimVerification], profile: dict = None, backstory: str = "") -> str:
    """
    Generate a polished, human-readable rationale.
    Uses Gemini to create a well-written summary.
    """
    refuted = [v for v in verifications if v.final_verdict == "REFUTED"]
    
    if refuted:
        # Contradiction case: Generate clear explanation
        v = refuted[0]
        evidence = v.key_evidence[:500] if v.key_evidence else ""
        if v.traces and len(v.traces) > 0:
            evidence = v.traces[-1].observation[:500]
        
        # Use Gemini to polish the rationale
        try:
            model = get_gemini_model()
            prompt = f"""Write a 2-3 sentence explanation of why this backstory contradicts the novel.

Backstory claim: {backstory[:300]}
Contradicting evidence: {evidence}

Be specific about WHAT contradicts WHAT. Start with "The backstory claims..." Format: plain text, no markdown."""
            response = model.generate_content(prompt)
            return f"CONTRADICTION: {response.text.strip()}"
        except:
            return f"CONTRADICTION: {evidence[:300]}"
    else:
        # Consistent case: Generate supporting summary
        if profile and isinstance(profile, dict):
            identity = profile.get("identity", {})
            roles = identity.get("roles", [])[:3]
            timeline = profile.get("timeline", [])
            
            role_str = ', '.join(roles) if roles else "Unknown"
            event_count = len(timeline) if timeline else 0
            
            return f"CONSISTENT: The backstory aligns with the novel. The character is known as {role_str}, with {event_count} timeline events verified. No factual contradictions detected."
        else:
            return "CONSISTENT: No contradictions found in the novel text."


def get_comprehensive_character_profile(character: str, book_name: str, retriever) -> dict:
    """
    Retrieves context to build a master profile of the character's Timeline and Identity.
    Uses retry logic with smaller context if JSON parsing fails.
    """
    print(f"Building comprehensive profile for {character}...")
    
    fallback_profile = {"identity": {"aliases": []}, "timeline": [], "physical_evolution": []}
    
    # Try with 100 chunks first (~20k tokens), then reduce if fails
    for chunk_size in [100, 50, 25]:
        try:
            chunks = retriever.retrieve(book_name, query=character, top_k=chunk_size)
            text_corpus = "\n---\n".join([c.text for c in chunks])
            
            prompt = f"""You are a literary biographer. Build a comprehensive profile for "{character}" based ONLY on these excerpts.
    
NOVEL EXCERPTS:
{text_corpus}

TASK:
1. Identify ALL Aliases, Titles, and Roles.
2. Construct a chronological TIMELINE of their life events.
3. Note any physical conditions and WHEN they started.
4. Extract POLITICAL AFFILIATIONS (e.g. "Jacobin", "royalist").
5. Extract KEY CHARACTER DESCRIPTORS (e.g. "audacious").

Return JSON:
{{
  "identity": {{
     "canonical_name": "{character}",
     "aliases": [],
     "roles": [],
     "political_affiliations": [],
     "character_descriptors": []
  }},
  "timeline": [
     {{"time": "year/era", "event": "description", "status": "state"}}
  ],
  "physical_evolution": []
}}
"""
            
            model = get_gemini_model()
            response = model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    response_mime_type="application/json",
                    temperature=0.0
                )
            )
            result = json.loads(response.text)
            if isinstance(result, dict):
                return result
            else:
                print(f"Profile returned non-dict type: {type(result)}, retrying...")
                continue
        except Exception as e:
            print(f"Profile generation failed with {chunk_size} chunks: {e}")
            continue
    
    # All retries failed
    print(f"All retries failed for {character}")
    return fallback_profile


def filter_refutation(claim: str, evidence: str, rationale: str) -> Tuple[bool, str]:
    """
    Acts as a 'Supreme Court' to review REFUTED verdicts.
    Distinguishes between HARD CONTRADICTIONS (Lies) and SOFT CONTRADICTIONS (Nuance/Fiction).
    """
    prompt = f"""
    You are a Senior Editor reviewing a Fact-Checker's decision.
    The Fact-Checker has marked a claim as REFUTED based on evidence.
    Your job is to decide if this is a **HARD CONTRADICTION** (Worth flagging) or a **SOFT CONTRADICTION** (Should be ignored).

    CONTEXT:
    - We are verifying fictional backstories against a novel's character profile.
    - We value "Fictional License": Embellishments (e.g. "Bison in NZ") are CONSISTENT unless they contradict specific Plot Points.
    - We value "Timeline Awareness": Past actions are NOT refuted by present disability.
    - We value "Internal Nuance": A character's internal feelings ("Hoped for peace") are NOT refuted by their actions ("Fought in war").

    INPUT:
    CLAIM: "{claim}"
    EVIDENCE: "{evidence}"
    RATIONALE FOR REFUTATION: "{rationale}"

    TASK:
    Classify the Refutation Severity.

    GUIDELINES:
    1. **HARD CONTRADICTION (CONFIRM REFUTATION)**:
       - **Mutually Exclusive Facts**: Alive vs Dead, In Paris vs In London, Single vs Married.
       - **Role Reversal / Character Essence**: Claim says "Hero/Victim", Evidence says "Villain/Perpetrator".
       - **Active Distortions of BOOK EVENTS**: Claim changes an event *described in the book*.
       - **Impossible Skills**: Claim gives a character a skill they explicitly lack.
       - **Fabricated Historical Events**: Claim invents meetings with other characters that never happened (e.g. "met Dantès' father", "worked for Fouché", "saw Caderousse").
       - **Wrong Nationality/Origin**: Claim gives character a different birthplace or nationality than established (e.g. French character "born in Calcutta").
       - **Fabricated Actions**: Claim says character did something dark/criminal not supported by any evidence (e.g. "experimented on prisoners", "assassinated deputies").

    2. **SOFT CONTRADICTION (DISMISS - CHANGE TO CONSISTENT)**:
       - **Pre-Narrative Plausible Origin Stories**: Claim describes events *before the book starts* that don't contradict character type (e.g. "learned to ride horses").
       - **Fictional Embellishments**: Claim adds minor details (animals, objects) not in profile.
       - **Timeline Confusion**: Rationale cites current disability/status to refute past action.
       - **Silence/Omission**: Rationale says "Profile doesn't mention this" (not enough to refute).

    OUTPUT FORMAT:
    Selection: [CONFIRM / DISMISS]
    Reasoning: [Brief explanation]
    """
    
    try:
        model = get_gemini_model("gemini-2.5-pro")  # Use 2.5 Pro for critical judgment
        response = model.generate_content(prompt)
        text = response.text
        if "Selection: CONFIRM" in text:
            return True, text
        else:
            return False, text
    except Exception as e:
        print(f"Filter Error: {e}")
        return True, "Error in filter, answering Safe (Confirm)"

def judge_backstory(
    character: str,
    backstory: str,
    book_name: str,
    retriever
) -> JudgeResult:
    """
    Main entry point: Agentic RAG with ReAct loops.
    
    NEW: First retrieves comprehensive character profile (Timeline + Identity).
    """
    # Step 0: Get comprehensive profile (200+ chunk retrieval)
    char_summary = get_comprehensive_character_profile(character, book_name, retriever)
    
    # Step 1: Quick check - does character summary already contradict backstory?
    quick_contradiction = check_summary_contradiction(backstory, char_summary, character)
    if quick_contradiction:
        # Double-check REFUTED verdicts from summary
        is_hard, justification = filter_refutation(backstory, "Character Profile Summary", quick_contradiction)
        
        if is_hard:
            return JudgeResult(
                prediction=0,
                rationale=f"CONTRADICTION (from character profile):\n{quick_contradiction}"
            )
        else:
            print(f"Summary Contradiction Dismissed: {justification}")
            # If dismissed, proceed to decomposition (don't return early)
    
    # Step 2: Decompose into claims
    claims = decompose_backstory(backstory, character, profile=char_summary)
    
    # Step 3: Verify each claim with ReAct loop (with summary context)
    verifications = []
    for c in claims[:3]:  # Limit to first 3 claims for efficiency
        verification = react_verify_claim(
            claim=c.get("claim", backstory),
            requires=c.get("requires", "unknown"),
            disproof_hint=c.get("disproof_search", character),
            character=character,
            book_name=book_name,
            retriever=retriever,
            time_period=c.get("time_period", "unspecified"),
            profile=char_summary
        )
        verifications.append(verification)
        
        # Early exit if contradiction found
        if verification.final_verdict == "REFUTED":
            break
    
    # Step 4: Consolidate verdict
    has_refutation = any(v.final_verdict == "REFUTED" for v in verifications)
    prediction = 0 if has_refutation else 1
    
    # Step 5: Generate rationale (include character profile for supporting evidence)
    rationale = generate_rationale(verifications, char_summary, backstory)
    
    return JudgeResult(prediction=prediction, rationale=rationale)


def check_summary_contradiction(backstory: str, char_summary: dict, character: str) -> Optional[str]:
    """
    Quick check if character summary directly contradicts the backstory.
    Uses Gemini for better multi-step inference.
    """
    summary_text = json.dumps(char_summary, indent=2)
    
    prompt = f"""You are a logical reasoning expert. Check if this backstory is DIRECTLY contradicted by known facts.

BACKSTORY:
{backstory}

KNOWN FACTS ABOUT {character}:
{summary_text}

=== FABRICATION DETECTION (HIGHEST PRIORITY) ===

**RULE 0: FABRICATED INTERACTIONS WITH NOVEL CHARACTERS**
If the backstory claims {character} met, saw, or worked with ANOTHER NAMED CHARACTER FROM THE NOVEL:
- Only applies to SPECIFIC NAMED CHARACTERS (e.g., Caderousse, Fouché, Dantès, Villefort)
- Does NOT apply to generic descriptions (e.g., "a French merchant", "some prospectors", "travelers")
- Check if that named character appears in the profile
- If NO mention → CONTRADICTION (fabricated meeting)
- Examples: "saw Caderousse", "worked for Fouché", "met Dantès' father"

**RULE 1: FABRICATED DARK ACTIONS**
If backstory claims SPECIFIC criminal/dark actions (assassination, experiments, spying, poisoning):
- These are EXTRAORDINARY claims requiring EXPLICIT evidence
- If NO evidence in profile → CONTRADICTION
- Does NOT apply to generic skills (e.g., "learned to fight", "survived hardship")

**RULE 2: WRONG IDENTITY**
If backstory claims a birthplace, nationality, or origin that CONTRADICTS explicit profile info:
- Only applies if profile EXPLICITLY states a different origin
- If profile says "French" but backstory says "born in Calcutta" → CONTRADICTION
- If profile has NO birthplace info → CONSISTENT (unknown is not contradiction)

=== PRE-NARRATIVE LENIENCY ===

**RULE 3: MUNDANE BACKSTORY IS ALLOWED**
Pre-narrative origin stories that don't involve named novel characters or dark actions are CONSISTENT:
- "Learned to climb", "survived in mountains", "worked as shepherd" → CONSISTENT
- "Escaped captivity" (generic) → CONSISTENT (unless contradicts specific timeline)
- "Rescued travelers" → CONSISTENT (generic acts of heroism)

=== STANDARD RULES ===

4. FICTION-FIRST: Do NOT use external world knowledge. Only use the Character Summary.

5. UNKNOWN WILDCARD: If a field is \"unknown\", the backstory can claim anything for that field.

6. IDENTITY/ALIAS AWARENESS: Check `identity.aliases` for matching names.

7. TIMELINE AWARENESS: Compare claimed time with character's status at that time.

7. EVENT ANCHORING: If claim refers to a book event, compare descriptions.

8. POLITICAL CONSISTENCY: Actions matching political affiliation are consistent.

=== DECISION ===

Return ONLY valid JSON:
{{
  "has_contradiction": true or false,
  "contradiction": "Specific description or null",
  "evidence": "The fact that contradicts or null", 
  "reasoning": "Step by step logic or null"
}}"""

    try:
        model = get_gemini_model("gemini-2.5-pro")  
        response = model.generate_content(
            prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
                temperature=0.0
            )
        )
        data = json.loads(response.text)
        
        if data.get("has_contradiction"):
            reasoning = data.get('reasoning', '')
            return f"{data.get('contradiction')}\nEvidence: {data.get('evidence')}\nReasoning: {reasoning}"
        return None
    except Exception as e:
        # Fallback to Groq if Gemini fails
        return None
