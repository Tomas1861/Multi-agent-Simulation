import json
import re
import numpy as np
from typing import Dict, List, Optional


class EmotionAnalyzer:
    """Score text, update agent emotions and identify possible contagion chains."""
    
    def __init__(self, llm):
        self.llm = llm
        self.emotion_dimensions = ['anger', 'anxiety', 'disappointment', 'trust', 'positivity']
        self.negative_emotions = ['anger', 'anxiety', 'disappointment']
        self._emotion_cache = {}
        self._emotion_cache_max_size = 5000
        
    def analyze_content_emotion(self, content: str) -> Dict[str, float]:
        """Score anger, anxiety, disappointment, positivity, negativity and misinformation likelihood on a 0–1 scale."""
        cache_key = (content or '').strip()
        if cache_key in self._emotion_cache:
            return self._emotion_cache[cache_key].copy()


        prompt = f"""      
Score the emotional content of the following text. Return the scores as JSON.

Text: {content}

Rate each dimension from 0 (absent) to 1 (very strong).
- anger: aggression, hostility or criticism
- anxiety: worry, panic or unease
- disappointment: discouragement, helplessness or pessimism
- positivity: constructive reasoning, reassurance, neutral advice or support
- negativity: overall negative sentiment
- misinformation: likelihood of exaggeration, distortion or rumor

Return JSON only:
{{"anger": 0.x, "anxiety": 0.x, "disappointment": 0.x, "positivity": 0.x, "negativity": 0.x, "misinformation": 0.x}}
"""
        
        try:
            result = self.llm.fast_run(prompt)
            json_match = re.search(r'\{[^}]+\}', result)
            if json_match:
                emotion_scores = json.loads(json_match.group())
                required_scores = {
                    'anger': 0.1,
                    'anxiety': 0.1,
                    'disappointment': 0.1,
                    'negativity': 0.1,
                    'misinformation': 0.0
                }
                for key, default in required_scores.items():
                    emotion_scores[key] = emotion_scores.get(key, default)

                if 'positivity' not in emotion_scores:
                    negative_average = (
                        float(emotion_scores.get('anger', 0.0)) +
                        float(emotion_scores.get('anxiety', 0.0)) +
                        float(emotion_scores.get('disappointment', 0.0)) +
                        float(emotion_scores.get('negativity', 0.0))
                    ) / 4
                    emotion_scores['positivity'] = 1.0 - negative_average

                for key in emotion_scores:
                    emotion_scores[key] = max(0.0, min(1.0, float(emotion_scores[key])))
                self._cache_emotion_scores(cache_key, emotion_scores)
                return emotion_scores
            else:
                return self._get_default_emotion_scores()
                
        except Exception as e:
            print(f'Emotion analysis failed: {e}')
            return self._get_default_emotion_scores()

    def _cache_emotion_scores(self, cache_key: str, emotion_scores: Dict[str, float]):
        if not cache_key:
            return

        if len(self._emotion_cache) >= self._emotion_cache_max_size:
            oldest_key = next(iter(self._emotion_cache))
            self._emotion_cache.pop(oldest_key, None)

        self._emotion_cache[cache_key] = emotion_scores.copy()
    
    def _get_default_emotion_scores(self) -> Dict[str, float]:
        """Return the default neutral emotion scores."""
        return {
            'anger': 0.1,
            'anxiety': 0.1,
            'disappointment': 0.1,
            'positivity': 0.5,
            'negativity': 0.1,
            'misinformation': 0.0
        }
    
    def update_agent_emotion(self, agent, perceived_emotions: Dict[str, float], 
                           own_action_emotion: Optional[Dict[str, float]] = None,is_intervention_started: bool = False):  # Whether the intervention phase has started.
        """Update the agent using perceived emotions and optional scores for its own action. Apply susceptibility, trust adjustments, reinforcement, positivity updates and decay."""
        for emotion in self.negative_emotions:
            if emotion in perceived_emotions:

                base_contagion = perceived_emotions[emotion]

                susceptibility = agent.emotion_susceptibility.get(emotion, 1.0)

                current_level = agent.emotion_vector[emotion]

                if not is_intervention_started:
                    resonance = 1.0 + 0.6 * current_level
                else:
                    resonance = 1.0 + 0.2 * current_level

                resistance_factor = 1.0 - getattr(agent, 'emotion_resistance', 0.0)

                delta = base_contagion * susceptibility * resonance * 0.2 * resistance_factor

                new_value = agent.emotion_vector[emotion] + delta
                agent.emotion_vector[emotion] = self._sigmoid_normalize(new_value)

        intervention_support = max(
            perceived_emotions.get('intervention_trust_boost', 0.0),
            perceived_emotions.get('intervention_positivity_boost', 0.0)
        )

        misinformation = perceived_emotions.get('misinformation', 0.0)
        negative_pressure = (
            perceived_emotions.get('anger', 0.0) * 0.4 +
            perceived_emotions.get('anxiety', 0.0) * 0.3 +
            perceived_emotions.get('disappointment', 0.0) * 0.3
        )
        trust_decay = misinformation * 0.18
        if negative_pressure > 0.45:
            trust_decay += (negative_pressure - 0.45) * 0.04
        if intervention_support > 0 and trust_decay > 0:
            mitigation = min(0.35, intervention_support * 0.25)
            trust_decay *= (1.0 - mitigation)
        if trust_decay > 0:
            agent.emotion_vector['trust'] = max(0.0, agent.emotion_vector['trust'] - trust_decay)

        if intervention_support > 0:
            trust_gain = min(0.07, intervention_support * 0.07)
            agent.emotion_vector['trust'] = min(1.0, agent.emotion_vector['trust'] + trust_gain)

        if own_action_emotion:
            for emotion, value in own_action_emotion.items():
                if emotion in agent.emotion_vector and value > 0.7:
                    # Strong emotional expression reinforces the corresponding emotion.
                    reinforcement = 1.1 + 0.1 * value
                    agent.emotion_vector[emotion] = min(1.0, 
                        agent.emotion_vector[emotion] * reinforcement)

        self._update_overall_positivity(agent)

        if is_intervention_started:
            self._apply_emotion_decay(agent, is_intervention_started)
    
    def _sigmoid_normalize(self, value: float, k: float = 5.0) -> float:
        """Map a value to the interval [0, 1] with a sigmoid."""
        return 1.0 / (1.0 + np.exp(-k * (value - 0.5)))
    
    def _update_overall_positivity(self, agent):
        """Update overall positivity from negative emotions and trust."""
        negative_weights = {'anger': 0.4, 'anxiety': 0.3, 'disappointment': 0.3}
        negative_sum = sum(
            agent.emotion_vector[emotion] * negative_weights.get(emotion, 0.33)
            for emotion in self.negative_emotions
        )
        
        target_positivity = 0.7 * (1.0 - negative_sum) + 0.3 * agent.emotion_vector['trust']
        current_positivity = agent.emotion_vector.get('positivity', 0.5)

        agent.emotion_vector['positivity'] = max(0.0, min(
            1.0,
            0.6 * current_positivity + 0.4 * target_positivity
        ))

        agent.emotion = agent.emotion_vector['positivity']
    
    def _apply_emotion_decay(self, agent, is_intervention_phase: bool = False):
        """Apply emotional decay to limit accumulation."""
        decay_rate = 0.09 if is_intervention_phase else 0.02

        for emotion in self.negative_emotions:
            baseline = 0.1
            current = agent.emotion_vector[emotion]
            agent.emotion_vector[emotion] = current - decay_rate * (current - baseline)

        trust_baseline = 0.5
        current_trust = agent.emotion_vector['trust']
        if current_trust < trust_baseline:
            recovery_rate = 0.04 if is_intervention_phase else 0.02
            agent.emotion_vector['trust'] = min(trust_baseline, 
                current_trust + recovery_rate)
    
    def calculate_emotion_distance(self, agent1, agent2) -> float:
        """Compute Euclidean distance between the agents' emotion vectors. Smaller distances indicate more similar states."""
        distance = 0.0
        for emotion in self.emotion_dimensions:
            if emotion in agent1.emotion_vector and emotion in agent2.emotion_vector:
                diff = agent1.emotion_vector[emotion] - agent2.emotion_vector[emotion]
                distance += diff ** 2
        return np.sqrt(distance)
    
    def get_emotion_summary(self, agent: object) -> str:
        """Summarize the agent's current emotional state in words."""
        emotions = agent.emotion_vector if hasattr(agent, 'emotion_vector') else {}

        dominant_emotion = None
        max_value = 0.3
        
        for emotion in self.negative_emotions:
            if emotions[emotion] > max_value:
                max_value = emotions[emotion]
                dominant_emotion = emotion

        if dominant_emotion == 'anger':
            intensity = "anger" if max_value > 0.7 else "dissatisfaction"
            return f"agitated and full of {intensity}"
        elif dominant_emotion == 'anxiety':
            intensity = "very anxious" if max_value > 0.7 else "worried"
            return f"{intensity} and uneasy"
        elif dominant_emotion == 'disappointment':
            intensity = "very disappointed" if max_value > 0.7 else "somewhat discouraged"
            return f"{intensity} and low in spirits"
        elif emotions['trust'] < 0.3:
            return "deeply distrustful of society"
        else:
            return "relatively calm"
    
    def detect_emotional_contagion_chains(self, agents: List, 
                                        interaction_history: List) -> List[Dict]:
        """Return candidate chains with their source, affected agents and start time.

        For each potential source, inspect the next nine interactions. The
        heuristic compares the target's negative emotion with 70% of the
        source's score for the same emotion.
        """
        chains = []

        for i, interaction in enumerate(interaction_history):
            if i == 0:
                continue
                
            source_agent = interaction.get('agent')
            if not source_agent:
                continue

            affected_agents = []
            for j in range(i + 1, min(i + 10, len(interaction_history))):
                target_interaction = interaction_history[j]
                target_agent = target_interaction.get('agent')

                if target_agent and self._is_emotionally_influenced(
                    source_agent, target_agent, interaction, target_interaction):
                    affected_agents.append({
                        'agent': target_agent,
                        'influence_strength': self._calculate_influence_strength(
                            source_agent, target_agent),
                        'time_gap': j - i
                    })
            
            if affected_agents:
                chains.append({
                    'source': source_agent,
                    'affected': affected_agents,
                    'dominant_emotion': self._get_dominant_emotion(source_agent),
                    'start_time': interaction.get('timestamp')
                })
        
        return chains
    
    def _is_emotionally_influenced(self, source, target, 
                                  source_interaction, target_interaction) -> bool:
        """Check whether the source may have influenced the target's emotional state."""
        source_emotion = source_interaction.get('expressed_emotion', {})
        target_emotion = target_interaction.get('expressed_emotion', {})
        
        for emotion in self.negative_emotions:
            if (source_emotion.get(emotion, 0) > 0.5 and
                target_emotion.get(emotion, 0) > source_emotion.get(emotion, 0) * 0.7):
                return True
        return False
    
    def _calculate_influence_strength(self, source, target) -> float:
        """Calculate emotional influence strength."""
        similarity = 1.0 - self.calculate_emotion_distance(source, target)
        return max(0.0, similarity)
    
    def _get_dominant_emotion(self, agent) -> str:
        """Identify the agent's dominant emotion."""
        max_emotion = 'neutral'
        max_value = 0.3
        
        for emotion in self.negative_emotions:
            if agent.emotion_vector[emotion] > max_value:
                max_value = agent.emotion_vector[emotion]
                max_emotion = emotion
        
        return max_emotion
