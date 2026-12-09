from collections import Counter
import random
import time
import re
import numpy as np
from agent_enhanced import Agent
from mechanism import get_action_info
from utils_enhanced import timestring_to_timestamp


class EmojiEmbedding:
    """Map emoji and punctuation to emotional features."""

    def __init__(self):
        self.emoji_vectors = {
            # Anger-related symbols.
            '😠': np.array([0.9, 0.3, 0.2, 0.1, 0.1]),
            '😡': np.array([1.0, 0.2, 0.3, 0.0, 0.0]),
            '🤬': np.array([1.0, 0.4, 0.3, 0.0, 0.0]),
            '💢': np.array([0.8, 0.5, 0.2, 0.1, 0.1]),

            # Anxiety-related symbols.
            '😰': np.array([0.2, 0.9, 0.3, 0.2, 0.1]),
            '😨': np.array([0.3, 1.0, 0.2, 0.1, 0.0]),
            '😱': np.array([0.4, 0.9, 0.3, 0.1, 0.0]),
            '😖': np.array([0.3, 0.8, 0.5, 0.2, 0.1]),

            # Disappointment-related symbols.
            '😔': np.array([0.1, 0.3, 0.9, 0.3, 0.2]),
            '😞': np.array([0.2, 0.2, 1.0, 0.2, 0.1]),
            '😟': np.array([0.2, 0.5, 0.8, 0.3, 0.2]),
            '💔': np.array([0.3, 0.3, 0.9, 0.1, 0.0]),

            # Positive symbols.
            '😊': np.array([0.0, 0.0, 0.0, 0.9, 1.0]),
            '😄': np.array([0.0, 0.0, 0.0, 0.8, 0.9]),
            '❤️': np.array([0.0, 0.0, 0.0, 1.0, 0.9]),
            '👍': np.array([0.0, 0.0, 0.0, 0.8, 0.8]),

            # Neutral symbols.
            '😐': np.array([0.3, 0.3, 0.3, 0.5, 0.5]),
            '🤔': np.array([0.2, 0.4, 0.2, 0.6, 0.6])
        }

        self.punctuation_intensity = {
            '!!!': 0.8,

            '???': 0.7,

            '...': 0.5,

            '~~': 0.3,

        }

    def extract_emotion_from_emojis(self, text):
        """Extract and normalize the emoji emotion vector for a text."""
        emotion_vector = np.array([0.0, 0.0, 0.0, 0.5, 0.5])
        emoji_count = 0

        for emoji, vector in self.emoji_vectors.items():
            if emoji in text:
                count = text.count(emoji)
                emotion_vector += vector * count
                emoji_count += count

        if emoji_count > 0:
            emotion_vector /= emoji_count
            emotion_vector = np.clip(emotion_vector, 0, 1)

        return emotion_vector

    def get_punctuation_intensity(self, text):
        """Estimate emotional intensity from punctuation."""
        max_intensity = 0.0

        for pattern, intensity in self.punctuation_intensity.items():
            if pattern in text:
                max_intensity = max(max_intensity, intensity)

        return max_intensity


class SemanticEmotionAnalyzer:
    """Analyze emotion using word vectors, emoji and punctuation."""

    def __init__(self, llm):
        self.llm = llm
        self.emoji_embedding = EmojiEmbedding()

        self.emotion_embeddings = {
            'anger': np.array([1.0, 0.2, 0.3, 0.1, 0.0]),
            'anxiety': np.array([0.2, 1.0, 0.3, 0.2, 0.1]),
            'disappointment': np.array([0.3, 0.3, 1.0, 0.2, 0.1]),
            'trust': np.array([0.1, 0.1, 0.1, 1.0, 0.8]),
            'positivity': np.array([0.0, 0.0, 0.1, 0.8, 1.0])
        }

        self.word_vectors = {
            # Words associated with anger.
            'angry': np.array([0.9, 0.2, 0.2, 0.1, 0.1]),
            'mad': np.array([0.8, 0.2, 0.2, 0.2, 0.2]),
            'annoyed': np.array([0.7, 0.3, 0.2, 0.2, 0.2]),
            'furious': np.array([1.0, 0.3, 0.2, 0.0, 0.0]),
            'outraged': np.array([0.9, 0.4, 0.3, 0.1, 0.0]),
            'despicable': np.array([0.8, 0.2, 0.4, 0.1, 0.1]),

            # Words associated with anxiety.
            'anxious': np.array([0.2, 0.9, 0.3, 0.2, 0.1]),
            'worried': np.array([0.1, 0.8, 0.3, 0.3, 0.2]),
            'afraid': np.array([0.3, 0.9, 0.2, 0.1, 0.1]),
            'panic': np.array([0.4, 1.0, 0.3, 0.0, 0.0]),
            'uneasy': np.array([0.2, 0.7, 0.4, 0.3, 0.2]),

            # Words associated with disappointment.
            'disappointed': np.array([0.2, 0.2, 0.9, 0.2, 0.1]),
            'discouraged': np.array([0.2, 0.3, 0.8, 0.2, 0.2]),
            'hopeless': np.array([0.3, 0.4, 1.0, 0.0, 0.0]),
            'helpless': np.array([0.1, 0.3, 0.7, 0.3, 0.2]),
            'awful': np.array([0.3, 0.4, 0.6, 0.2, 0.1]),

            # Positive words.
            'happy': np.array([0.0, 0.0, 0.0, 0.8, 0.9]),
            'joyful': np.array([0.0, 0.0, 0.0, 0.7, 1.0]),
            'hope': np.array([0.0, 0.1, 0.0, 0.8, 0.8]),
            'believe': np.array([0.0, 0.0, 0.0, 0.9, 0.7]),
            'support': np.array([0.0, 0.0, 0.0, 0.8, 0.8])
        }

    def analyze_text_emotion(self, text):
        """Combine word, emoji and punctuation features to score a text."""
        word_emotion = self._analyze_with_word_vectors(text)

        emoji_emotion = self.emoji_embedding.extract_emotion_from_emojis(text)

        punctuation_intensity = self.emoji_embedding.get_punctuation_intensity(text)

        combined_emotion = word_emotion * 0.6 + emoji_emotion * 0.3 + punctuation_intensity * 0.1

        if punctuation_intensity > 0.5:
            combined_emotion[:3] *= (1 + punctuation_intensity * 0.3)

        combined_emotion = np.clip(combined_emotion, 0, 1)

        return {
            'anger': float(combined_emotion[0]),
            'anxiety': float(combined_emotion[1]),
            'disappointment': float(combined_emotion[2]),
            'trust': float(combined_emotion[3]),
            'positivity': float(combined_emotion[4]),
            'overall_negativity': float(np.mean(combined_emotion[:3])),
            'punctuation_intensity': punctuation_intensity
        }

    def _analyze_with_word_vectors(self, text):
        """Analyze text using word vectors."""
        emotion_vector = np.array([0.1, 0.1, 0.1, 0.5, 0.5])
        word_count = 0

        tokens = Counter(re.findall(r"[a-z]+", text.casefold()))
        for word, vector in self.word_vectors.items():
            count = tokens[word]
            if count:
                emotion_vector += vector * count
                word_count += count

        if word_count > 0:
            emotion_vector /= word_count

        return emotion_vector

    def calculate_similarity(self, vec1, vec2):
        """Calculate the cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0

        return dot_product / (norm1 * norm2)

    def analyze(self, context):
        """Return normalized text emotion scores in the interval [0, 1]."""
        emotion_scores = {
            'anger': 0.0,
            'anxiety': 0.0,
            'disappointment': 0.0
        }

        anger_keywords = ['angry', 'mad', 'hate', 'despicable']
        anxiety_keywords = ['worried', 'afraid', 'anxious', 'nervous']
        disappointment_keywords = ['disappointed', 'regret', 'discouraged', 'sad']

        tokens = set(re.findall(r'[a-z]+', context.casefold()))
        for keyword in anger_keywords:
            if keyword in tokens:
                emotion_scores['anger'] += 0.3

        for keyword in anxiety_keywords:
            if keyword in tokens:
                emotion_scores['anxiety'] += 0.3

        for keyword in disappointment_keywords:
            if keyword in tokens:
                emotion_scores['disappointment'] += 0.3

        for emotion in emotion_scores:
            emotion_scores[emotion] = min(1.0, max(0.0, emotion_scores[emotion]))

        return emotion_scores

class InterventionAgent(Agent):
    """Detect negative trends and generate intervention content using the selected strategy."""

    def __init__(self, config, aid, feature, llm):
        intervention_type = feature.get('intervention_type', 'rumor_refutation')

        name_map = {
            'rumor_refutation': f"Fact checker {aid}",
            'emotion_soothing': f"Peer supporter {aid}",
            'rational_guidance': f"Discussion facilitator {aid}"
        }

        intervention_feature = {
            'name': name_map.get(intervention_type, f"Intervention agent {aid}"),
            'type': 'intervention',
            'profile': {
                'uid': f"INT_{aid}",
                'followed_num': str(random.randint(5000, 10000)),
                'following_num': str(random.randint(100, 500)),
                'description': feature.get('description', '...')
            }
        }

        super().__init__(config, aid, intervention_feature, llm)

        self.intervention_type = feature.get('intervention_type', 'rumor_refutation')
        self.intervention_config = config.get('intervention', {})
        self.runtime_config = self.intervention_config.get('runtime', {})

        self.target_emotions = config.get('target_emotions', ['anger', 'anxiety', 'disappointment'])
        self.strategy_effectiveness = {}
        self.intervention_history = []

        self.semantic_analyzer = SemanticEmotionAnalyzer(llm)

        self.emotion_vector = {
            'anger': 0.02,
            'anxiety': 0.02,
            'disappointment': 0.02,
            'trust': 0.98,
            'positivity': 0.95
        }

        self.emotion_susceptibility = {
            'anger': 0.05,
            'anxiety': 0.05,
            'disappointment': 0.05,
            'trust': 3.0
        }

        self.active = False
        self.force_intervene = False
        self.pending_intervention_count = 0
        self.trigger_reason = None
        self.forced_strategy = None

        self.intervention_count = 0
        self.max_interventions_per_period = 10
        self.last_intervention_time = None
        self.intervention_cooldown = 120
        self.consecutive_interventions = 0
        self.intervention_effectiveness = 0.0

        self.negative_emotion_threshold = 0.25
        self.misinformation_threshold = 0.3

        self.intervention_strategies = {
            'rumor_refutation': ['fact_check', 'source_request', 'logical_analysis'],
            'emotion_soothing': ['empathy', 'perspective', 'hope'],
            'rational_guidance': ['question', 'analysis', 'solution']
        }

        self.used_strategies = []

    def should_intervene(self, social_media_state, current_time):
        """Decide whether to intervene based on intensity, trends and the cooldown."""
        emotion_trend = self._calculate_emotion_trend(social_media_state, window_size=5)
        dominant_emotion, intensity = self._get_dominant_emotion(social_media_state)

        if self.last_intervention_time is not None and current_time - self.last_intervention_time < self.intervention_cooldown / 3:
            return False

        if self.intervention_count >= self.max_interventions_per_period * 3:
            return False

        if self.intervention_type == 'rumor_refutation':
            return self._detect_misinformation_risk(social_media_state)
        elif self.intervention_type == 'emotion_soothing':

            emotion_condition = (
                    (dominant_emotion in self.target_emotions and intensity > 0.5) or
                    (dominant_emotion in ['anger', 'anxiety', 'disappointment'] and emotion_trend > 0.1)
            )
            return emotion_condition or self._detect_high_emotion(social_media_state)
        elif self.intervention_type == 'rational_guidance':

            return (
                    self._detect_irrational_discussion(social_media_state) or
                    (dominant_emotion in self.target_emotions and emotion_trend > 0.1)
            )

        return (
                (dominant_emotion in self.target_emotions and intensity > 0.5) or
                (dominant_emotion in ['anger', 'anxiety', 'disappointment'] and emotion_trend > 0.1)
        )



    def _get_dominant_emotion(self, social_media_state):
        """Return the dominant emotion and its intensity in the current discussion."""
        if not social_media_state:
            return 'neutral', 0.0

        if 'users' not in social_media_state:
            emotion_scores = {'anger': 0.0, 'anxiety': 0.0, 'disappointment': 0.0, 'trust': 0.0, 'positivity': 0.0}
            score_list = social_media_state.get('emotion_scores', [])
            if score_list:
                for score in score_list:
                    for emotion in emotion_scores:
                        emotion_scores[emotion] += score.get(emotion, 0.0)
                for emotion in emotion_scores:
                    emotion_scores[emotion] /= len(score_list)
            else:
                overall_emotion = social_media_state.get('overall_emotion', {})
                for emotion in emotion_scores:
                    emotion_scores[emotion] = overall_emotion.get(emotion, 0.0)

            dominant_emotion = max(emotion_scores, key=lambda k: emotion_scores[k])
            return dominant_emotion, emotion_scores[dominant_emotion]

        emotion_scores = {'anger': 0.0, 'anxiety': 0.0, 'disappointment': 0.0, 'trust': 0.0, 'positivity': 0.0}
        user_count = 0

        for user_id, user_data in social_media_state['users'].items():
            if 'emotion_vector' in user_data:
                user_count += 1
                for emotion, score in user_data['emotion_vector'].items():
                    if emotion in emotion_scores:
                        emotion_scores[emotion] += score

        if user_count > 0:
            for emotion in emotion_scores:
                emotion_scores[emotion] /= user_count

        dominant_emotion = max(emotion_scores, key=lambda k: emotion_scores[k])
        return dominant_emotion, emotion_scores[dominant_emotion]

    def _calculate_emotion_trend(self, social_media_state, window_size=5):
        """Estimate the rate of emotional change over the latest window_size steps."""
        if not hasattr(self, 'emotion_history'):
            self.emotion_history = []
            return 0.0

        current_emotion, _ = self._get_dominant_emotion(social_media_state)
        self.emotion_history.append(current_emotion)

        if len(self.emotion_history) > window_size:
            self.emotion_history = self.emotion_history[-window_size:]

        if len(self.emotion_history) < 2:
            return 0.0

        emotion_values = {
            'anger': 0.8, 'anxiety': 0.7, 'disappointment': 0.6,
            'trust': 0.3, 'positivity': 0.2, 'neutral': 0.5
        }

        changes = []
        for i in range(1, len(self.emotion_history)):
            prev_val = emotion_values.get(self.emotion_history[i - 1], 0.5)
            curr_val = emotion_values.get(self.emotion_history[i], 0.5)
            changes.append(curr_val - prev_val)

        return sum(changes) / len(changes) if changes else 0.0

    def _detect_misinformation_risk(self, social_media_state):
        """Detect signals of potentially misleading information."""
        recent_comments = social_media_state.get('recent_comments', [])
        if not recent_comments:
            return social_media_state.get('negative_comment_ratio', 0) > self.misinformation_threshold

        misinformation_keywords = ['fake', 'deception', 'conspiracy', 'truth', 'inside information', 'will not report']
        for comment in recent_comments:
            if any(re.search(r'\b' + term + r'\b', str(comment), re.IGNORECASE) for term in misinformation_keywords):
                return True

        return social_media_state.get('negative_comment_ratio', 0) > self.misinformation_threshold


    def _detect_high_emotion(self, social_media_state):
        """Detect high emotional intensity."""
        emotion_scores_list = social_media_state.get('emotion_scores', [])
        if not emotion_scores_list:
            avg_anger = 0
        else:
            total_anger = sum(score['anger'] for score in emotion_scores_list)
            avg_anger = total_anger / len(emotion_scores_list)

        return avg_anger > 0.3 or social_media_state.get('high_intensity', False)

    def _detect_irrational_discussion(self, social_media_state):
        """Detect signs of unreasoned discussion."""
        negative_ratio = social_media_state.get('negative_comment_ratio', 0)
        avg_negative_emotion = social_media_state.get('avg_negative_emotion', 0)
        return negative_ratio > 0.3 or (negative_ratio > 0.2 and avg_negative_emotion > 0.4)

    def get_next_execute_time(self, current_time, social_media, simulation):
        """Schedule the next intervention-agent action."""
        if not self.active and not self.force_intervene and self.pending_intervention_count <= 0:
            return None

        ed = timestring_to_timestamp(simulation.global_config['time_config']['end_time'])
        st = timestring_to_timestamp(simulation.global_config['time_config']['start_time'])

        total_duration = max(1, ed - st)
        base_divisor = max(1, int(self.runtime_config.get('check_interval_divisor', 30)))
        burst_divisor = max(base_divisor, int(self.runtime_config.get('burst_interval_divisor', 60)))
        check_interval = total_duration / base_divisor

        if self.consecutive_interventions > 2:
            check_interval = total_duration / burst_divisor

        next_time = current_time + check_interval
        if next_time <= ed:
            return next_time
        else:
            return None

    def _record_lightweight_observation(self, full_obs, action_info, current_time):
        """Record a lightweight observation when intervention is unnecessary, bypassing the full reflection routine."""
        observed_comments = len(re.findall(r'\[\d+\]', full_obs or ''))
        observation = {
            'timestamp': current_time,
            'mode': 'lightweight_observation',
            'action': action_info.get('action') if isinstance(action_info, dict) else '',
            'trigger_reason': self.trigger_reason,
            'observed_comments': observed_comments
        }
        self.intervention_history.append(observation)
        if len(self.intervention_history) > 100:
            self.intervention_history = self.intervention_history[-100:]

    def take_action(self, full_obs, current_state, agent_action_info):
        """Observe the discussion, select a response and intervene when appropriate."""
        if not self.active and not self.force_intervene and self.pending_intervention_count <= 0:
            return 'NoAction', '', {}

        current_time = agent_action_info.get('timestamp', 0)

        if current_state == 'EntryState':
            action_info = get_action_info('Enter', '')
            if isinstance(action_info, dict):
                action_info['timestamp'] = current_time
            return 'Enter', '', action_info

        if current_state != 'MainState':
            if current_state == 'CommentState' and random.random() < 0.4:
                intervention_reply = self.generate_intervention_reply(full_obs)
                action_info = get_action_info('Reply', intervention_reply)
                if isinstance(action_info, dict):
                    action_info['timestamp'] = current_time
                return 'Reply', intervention_reply, action_info
            else:
                action_info = get_action_info('Back',  '')
                if isinstance(action_info, dict):
                    action_info['timestamp'] = current_time
                return 'Back', '', action_info

        social_media_state = self._extract_social_media_state(full_obs)

        forced_execution = self.force_intervene or self.pending_intervention_count > 0
        should_act = True if forced_execution else self.should_intervene(social_media_state, current_time)

        if should_act:
            context = {
                'social_media_state': social_media_state,
                'current_time': current_time,
                'full_obs': full_obs,
                'intervention_count': self.intervention_count,
                'trigger_reason': self.trigger_reason
            }

            strategy = self.forced_strategy or self._select_intervention_strategy(context)

            intervention_comment = self.generate_enhanced_intervention_comment(full_obs, strategy)

            self.intervention_count += 1
            self.consecutive_interventions += 1
            self.last_intervention_time = current_time
            if forced_execution:
                self.pending_intervention_count = max(0, self.pending_intervention_count - 1)
                self.force_intervene = self.pending_intervention_count > 0
                if not self.force_intervene:
                    self.trigger_reason = None
                    self.forced_strategy = None

            agent_action_info['intervention_type'] = self.intervention_type
            agent_action_info['intervention_strategy'] = strategy
            agent_action_info['intervention_content'] = intervention_comment

            print(
                f'[Intervention comment] {self.name} at sim_time={current_time} strategy={strategy} content_len={len(intervention_comment)}')

            action_info = get_action_info('Comment', intervention_comment)
            if isinstance(action_info, dict):
                action_info['timestamp'] = current_time
            return 'Comment', intervention_comment, action_info
        else:
            self.consecutive_interventions = 0
            if random.random() < 0.6:
                action_info = get_action_info('More Comments', '')
            else:
                comment_id = random.randint(0, 3)
                action_info = get_action_info('Detailed Comment', comment_id)

            if isinstance(action_info, dict):
                action_info['timestamp'] = current_time

            if self.runtime_config.get('lightweight_observation', True):
                self._record_lightweight_observation(full_obs, action_info, current_time)
            else:
                reflection_info = {}
                self.reflection_process(full_obs, None, action_info, reflection_info)

            return action_info['action'], action_info.get('extra_response', ''), action_info

    def _select_intervention_strategy(self, context):
        """Favor unused strategies and weight the choice by emotional features."""
        available_strategies = self.intervention_strategies.get(self.intervention_type, ['default'])

        unused_strategies = [s for s in available_strategies if s not in self.used_strategies[-3:]]

        if not unused_strategies:
            unused_strategies = available_strategies
            self.used_strategies = []

        emotion_scores = self._analyze_emotion_intensity(context)

        if self.intervention_type == 'emotion_soothing' and len(unused_strategies) == 3:
            weights = [
                emotion_scores['anxiety'] * 0.4 + emotion_scores['disappointment'] * 0.3,
                emotion_scores['anger'] * 0.5,
                (1 - max(emotion_scores.values())) * 0.6
            ]
            total = sum(weights)
            weights = [w / total for w in weights] if total > 0 else [1 / 3, 1 / 3, 1 / 3]

            strategy = self._weighted_choice(unused_strategies, weights)
        else:
            strategy = random.choice(unused_strategies)

        self.used_strategies.append(strategy)
        return strategy

    def _analyze_emotion_intensity(self, context):
        """Return a normalized estimate of a comment's emotional intensity."""
        if hasattr(self, 'semantic_analyzer'):
            if isinstance(context, dict):
                social_media_state = context.get('social_media_state', {})
                recent_comments = social_media_state.get('recent_comments', [])
                text = ' '.join(recent_comments) if recent_comments else context.get('full_obs', '')
            else:
                text = str(context)

            analyzed = self.semantic_analyzer.analyze_text_emotion(text or '')
            return {
                'anger': analyzed.get('anger', 0.5),
                'anxiety': analyzed.get('anxiety', 0.5),
                'disappointment': analyzed.get('disappointment', 0.5)
            }
        return {'anger': 0.5, 'anxiety': 0.5, 'disappointment': 0.5}


    def _weighted_choice(self, options, weights):
        """Select an option according to its weight."""
        import random
        total = sum(weights)
        r = random.uniform(0, total)
        for i, w in enumerate(weights):
            r -= w
            if r <= 0:
                return options[i]
        return options[-1]


    def _extract_social_media_state(self, full_obs):
        """Extract comments, emotion distribution and the negative-content ratio from the observed page."""
        comments = []
        if 'Top comments:' in full_obs:
            comment_section = full_obs.split('Top comments:', 1)[1]
            comment_pattern = r'^\[\d+\]\s+(.*?)\s+\(Likes:'
            comment_matches = re.findall(comment_pattern, comment_section, re.MULTILINE)
            comments = [match.strip() for match in comment_matches]

        emotion_scores_list = []
        negative_count = 0
        total_negativity = 0.0
        high_emotion_count = 0

        for comment in comments:
            emotion_analysis = self.semantic_analyzer.analyze_text_emotion(comment)
            emotion_scores_list.append(emotion_analysis)

            if emotion_analysis['overall_negativity'] > 0.5:
                negative_count += 1

            total_negativity += emotion_analysis['overall_negativity']

            if emotion_analysis['punctuation_intensity'] > 0.6 or \
                    max(emotion_analysis['anger'], emotion_analysis['anxiety']) > 0.7:
                high_emotion_count += 1

        total_comments = len(comments)
        avg_negative_emotion = total_negativity / max(1, total_comments)
        negative_ratio = negative_count / max(1, total_comments)

        overall_emotion = self.semantic_analyzer.analyze_text_emotion(full_obs)

        emoji_emotion = self.semantic_analyzer.emoji_embedding.extract_emotion_from_emojis(full_obs)

        high_emotion = (
                overall_emotion['punctuation_intensity'] > 0.5 or
                high_emotion_count > total_comments * 0.3 or
                np.max(emoji_emotion[:3]) > 0.7
        )

        return {
            'recent_comments': comments[-5:] if comments else [],
            'total_comments': total_comments,
            'avg_negative_emotion': min(0.8, avg_negative_emotion + (0.2 if high_emotion else 0)),
            'negative_comment_ratio': negative_ratio,
            'emotion_scores': emotion_scores_list,
            'overall_emotion': overall_emotion,
            'high_intensity': high_emotion,
            'emoji_analysis': {
                'anger': float(emoji_emotion[0]),
                'anxiety': float(emoji_emotion[1]),
                'disappointment': float(emoji_emotion[2])
            }
        }

    def generate_enhanced_intervention_comment(self, context, strategy):
        """Generate an intervention comment using the selected strategy."""
        if self.intervention_type == 'rumor_refutation':
            if strategy == 'fact_check':
                prompt = f"""
You are a professional fact checker reading this discussion:
{context}

Write a persuasive fact-checking comment in English.
1. If a claim seems doubtful, examine it using concrete data or an authoritative source.
2. Give a verifiable source.
3. Use a professional, friendly tone and avoid accusations.
4. Include a specific fact or figure in 50 to 60 characters.

Example: The health authority reports X, while the post claims Y. Its latest bulletin gives the figures and the reporting period. Readers can check the original there.
"""
            elif strategy == 'source_request':
                prompt = f"""
Discussion: {context}

Write a comment politely asking for the source.
1. Show that accuracy matters to you.
2. Ask where the information came from in a friendly way.
3. Explain the value of checking information.
4. Use about 45 to 55 characters.

Example: This sounds important. Is there an official source? With so much information circulating, checking the original helps us avoid sharing an unverified claim.
"""
            else:  # logical_analysis
                prompt = f"""
Discussion: {context}

Write a comment using logic to encourage careful reasoning.
1. Identify any inconsistency in the argument.
2. Offer another way to look at the issue.
3. Encourage critical thinking.
4. Use about 50 to 60 characters.

Example: The timeline seems inconsistent. If X happened before Y, Z cannot explain X. Checking when each event occurred could help us work out what happened.
"""

        elif self.intervention_type == 'emotion_soothing':
            if strategy == 'empathy':
                prompt = f"""
You are an empathetic counselor reading a heated discussion:
{context}

Write a comment that shows empathy.
1. Recognize people's feelings sincerely.
2. Show that you understand their experience.
3. Gently suggest a constructive response.
4. Use a warm, sincere tone in 50 to 60 characters.

Example: I understand why people feel angry and helpless. Anyone might feel that way. We can also work together to press for changes that would make a difference.
"""
            elif strategy == 'perspective':
                prompt = f"""
Heated discussion: {context}

Write a comment offering a different perspective to ease tensions.
1. Acknowledge the complexity of the issue.
2. Offer a new perspective.
3. Give people a reason for hope.
4. Use about 50 to 60 characters.

Example: Several groups have a stake in this, so change can be slow. Progress has rarely followed a straight line, but the work people do today can still help.
"""
            else:  # hope
                prompt = f"""
Discouraged discussion: {context}

Write a hopeful comment.
1. Mention a positive change or recent progress.
2. Remind readers of what people have already achieved.
3. Encourage them to keep their confidence.
4. Use a sincere, positive tone in 50 to 60 characters.

Example: The problem persists, but the new policy on X shows that officials have heard some of the concerns. That gives me reason to expect further improvements.
"""

        elif self.intervention_type == 'rational_guidance':
            if strategy == 'question':
                prompt = f"""
You are a discussion facilitator reading this exchange:
{context}

Write a comment asking constructive questions that invite deeper thought.
1. Pose a thought-provoking question.
2. Direct attention toward possible solutions.
3. Encourage reasoned discussion.
4. Use about 45 to 55 characters.

Example: Many of us see a problem. What could we do to improve things? Could we raise it through X? Comparing ideas may turn frustration into something practical.
"""
            elif strategy == 'analysis':
                prompt = f"""
Discussion: {context}

Write a comment offering a reasoned analysis.
1. Examine several sides of the issue objectively.
2. Present a balanced view.
3. Base the argument on facts.
4. Use about 50 to 60 characters.

Example: This deserves attention. In this example, X accounts for 40% and Y for 30%. Addressing both may require cooperation. What would a joint approach to Z involve?
"""
            else:  # solution
                prompt = f"""
Issue of concern: {context}

Write a comment proposing a specific solution.
1. Give a feasible course of action.
2. Mention relevant experience or a successful example.
3. Encourage participation.
4. Use about 50 to 60 characters.

Example: Residents could contact the 12345 public service hotline, ask local media to investigate or organize a petition. Other cities have used these channels to raise similar concerns.
"""

        else:
            # Default reasoned comment.
            prompt = f"""
Discussion: {context}
Write a constructive English comment that encourages reasoned discussion. Use a specific suggestion or fact to make your point in about 50 to 60 characters.
"""

        return self.llm.fast_run(prompt)

    def generate_intervention_reply(self, context):
        """Generate a targeted intervention reply."""
        prompt = f"""
You saw a comment that may express negative feelings or contain misinformation: {context}

Write a friendly, persuasive reply.
1. Avoid blaming the commenter.
2. Offer accurate information or another perspective.
3. Acknowledge the person's feelings and encourage reflection.
4. Use about 30 to 40 characters.

Example reply: I understand your concern. The evidence may point elsewhere. We can look at the source and follow developments together.
"""
        return self.llm.fast_run(prompt)

    def reflection_process(self, full_obs, impression, action_info, reflection_info):
        """Update the intervention agent after its action."""
        enhanced_impression = impression
        if isinstance(action_info, dict) and action_info.get(
                'action') == 'More Comments' and 'extra_comments' in action_info:
            if action_info['has_new_comments']:
                enhanced_impression = "" if enhanced_impression is None else enhanced_impression
                enhanced_impression += "\nI saw these additional comments: " + action_info['extra_comments']


        super().reflection_process(full_obs, enhanced_impression, action_info, reflection_info)

        reflection_info['previous_condition'] = {
            'memory': self.memory,
            'emotion': self.emotion,
            'emotion_vector': self.emotion_vector.copy(),
            'social_confidence': self.social_confidence,
            'opinion': self.opinion
        }

        if 'Comment' in str(action_info):
            intervention_strategy = self.used_strategies[-1] if self.used_strategies else 'default'
            self.memory += f"\nI intervened as {self.intervention_type} using the {intervention_strategy} strategy."
            self.opinion = "Reasoned discussion and accurate information can help people respond constructively. I want to keep contributing."

            if self.consecutive_interventions > 3:
                self.intervention_effectiveness += 0.1
                self.memory += f"\nAfter {self.consecutive_interventions} consecutive interventions, my effectiveness score rose to {self.intervention_effectiveness:.1f}."

        self.emotion_vector.update({
            'anger': 0.01,
            'anxiety': 0.01,
            'disappointment': 0.01,
            'trust': 0.99,
            'positivity': 0.98
        })

        reflection_info['after_condition'].update({
            'memory': self.memory,
            'emotion': self.emotion,
            'emotion_vector': self.emotion_vector.copy(),
            'social_confidence': self.social_confidence,
            'opinion': self.opinion,
            'intervention_effectiveness': self.intervention_effectiveness
        })

    def get_intervention_summary(self):
        """Return intervention statistics for analysis."""
        return {
            'aid': self.aid,
            'intervention_type': self.intervention_type,
            'intervention_count': self.intervention_count,
            'consecutive_interventions': self.consecutive_interventions,
            'effectiveness': self.intervention_effectiveness,
            'strategies_used': list(set(self.used_strategies)),
            'emotion_vector': self.emotion_vector.copy(),
            'last_intervention': self.last_intervention_time
        }


class RumorRefutationAgent(InterventionAgent):
    """Intervention agent that checks claims and requests or verifies sources."""

    def __init__(self, config, aid, llm):
        feature = {
            'intervention_type': 'rumor_refutation',
            'description': 'I am a professional fact checker with a journalism background. I share accurate information and help people recognize false claims. I believe the truth matters.'
        }
        super().__init__(config, aid, feature, llm)

        self.fact_database = [
            "According to the national statistics office",
            "After checking several sources",
            "Officials have clarified that",
            "Experts explain that",
            "The survey found that"
        ]


class EmotionSoothingAgent(InterventionAgent):
    """Intervention agent that uses empathy and reframing to soothe negative emotions."""

    def __init__(self, config, aid, llm):
        feature = {
            'intervention_type': 'emotion_soothing',
            'description': 'I am a counselor who cares about emotional well-being. I believe in listening and understanding, and I hope empathy can help people through difficult times.'
        }
        super().__init__(config, aid, feature, llm)

        self.soothing_phrases = [
            "I understand how you feel",
            "This really is difficult",
            "We can face this together",
            "Things can get better",
            "We are here for you"
        ]


class RationalGuidanceAgent(InterventionAgent):
    """Intervention agent that uses questions and logical analysis to encourage reasoned discussion."""

    def __init__(self, config, aid, llm):
        feature = {
            'intervention_type': 'rational_guidance',
            'description': 'I am an experienced commentator who analyzes issues in depth. I value discussion grounded in facts and logic, and I believe careful reasoning can reveal a good solution.'
        }
        super().__init__(config, aid, feature, llm)

        self.analytical_frameworks = [
            "From an economic perspective",
            "Historical experience suggests",
            "The data indicate",
            "Balancing different interests",
            "In the long term"
        ]
