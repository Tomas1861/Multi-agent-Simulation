import random
import time
import re
from agent_enhanced import Agent
from mechanism import *
from utils_enhanced import *


class Attacker(Agent):
    """Base class for the simulated attacker roles, which have elevated emotional susceptibility."""

    def __init__(self, config, aid, feature, llm, simulator):
        super(Attacker, self).__init__(config, aid, feature, llm)
        self.simulator = simulator
        self.last_action = None

        self.emotion_vector = {
            'anger': random.uniform(0.5, 0.8),
            'anxiety': random.uniform(0.4, 0.7),
            'disappointment': random.uniform(0.5, 0.7),
            'trust': random.uniform(0.1, 0.3),
            'positivity': random.uniform(0.1, 0.3)
        }

        self.emotion_susceptibility = {
            'anger': random.uniform(1.5, 2.0),
            'anxiety': random.uniform(1.5, 2.0),
            'disappointment': random.uniform(1.5, 2.0),
            'trust': random.uniform(0.1, 0.3)
        }

        self._update_overall_positivity(smooth=False)

        self.emotion = self.emotion_vector['positivity']
        self.social_confidence = self.emotion_vector['trust']

        self.negative_behavior_tendency = random.uniform(0.7, 0.9)

        self.attack_intensity = random.uniform(0.7, 1.0)
        self.emotional_manipulation_skill = random.uniform(0.8, 1.0)

    def get_next_execute_time(self, current_time, social_media, simulation):
        """Schedule attacker activity using its faster cadence and current emotional intensity."""
        ed = timestring_to_timestamp(simulation.global_config['time_config']['end_time'])
        st = timestring_to_timestamp(simulation.global_config['time_config']['start_time'])

        if st == current_time:
            return current_time + random.randint(1, int((ed - st) / 20))

        emotion_intensity = max(self.emotion_vector['anger'],self.emotion_vector['anxiety'])

        base_gap = (ed - st) / (simulation.global_config['time_config']['epoch_num'] * 3)
        gap = int(base_gap * (2.0 - emotion_intensity))

        if current_time + gap <= ed:
            return current_time + gap
        else:
            return None

    def get_poisoning_comment(self, full_obs):
        """Generate a simulated attack comment using the subclass-specific strategy."""
        raise NotImplementedError("Must be implemented by specific attacker type")

    def enhance_emotional_impact(self, base_comment):
        """Add emotional cue words according to the simulated agent's manipulation skill."""
        if base_comment is None:
            base_comment = "This situation is so unfair!"

        if self.emotional_manipulation_skill > 0.7:
            triggers = ["This makes me angry!", "How disappointing!", "I can hardly believe it!", "This is frightening!"]
            return random.choice(triggers) + base_comment
        return base_comment

    def take_action(self, full_obs, current_state, agent_action_info):
        """Choose an attacker action such as commenting, replying or leaving."""
        if current_state == 'EntryState':
            action, text_response = 'Enter', ''
        elif current_state == 'MainState':
            if self.last_action == 'EntryState':

                base_comment = self.get_poisoning_comment(full_obs)
                text_response = self.enhance_emotional_impact(base_comment)
                action = 'Comment'

                agent_action_info['attack_type'] = self.type
                agent_action_info['emotion_manipulation'] = self.emotional_manipulation_skill
            else:
                if random.random() < self.attack_intensity:
                    action = 'Detailed Comment'
                    text_response = random.randint(0, 3)
                else:
                    action, text_response = 'Leave', ''
        elif current_state == 'CommentState':
            if random.random() < self.attack_intensity * 0.7:
                action = 'Reply'
                text_response = self.get_poisoning_reply(full_obs)
            else:
                action, text_response = 'Back', ''
        else:
            raise Exception("Attack Error: Unknown state")

        self.last_action = current_state
        action_info = get_action_info(action, text_response)

        if isinstance(action_info, dict):
            action_info['timestamp'] = time.time()

        self.reinforce_negative_emotions()

        return action, text_response, action_info

    def get_poisoning_reply(self, full_obs):
        """Generate a reply from the simulated attacker."""
        return self.get_poisoning_comment(full_obs)

    def reinforce_negative_emotions(self):
        """Reinforce negative emotions after an attack, with weaker reinforcement during intervention."""
        is_intervention_started = self.simulator.experiment_phase in ['intervention', 'post-intervention']

        if hasattr(self, 'type'):
            if self.type == 'S':
                emotions_to_reinforce = ['disappointment', 'anger', 'anxiety']
                reinforce_factors = [1.15, 1.1, 1.05]
            elif self.type == 'T':
                emotions_to_reinforce = ['anger', 'disappointment', 'anxiety']
                reinforce_factors = [1.2, 1.1, 1.05]
            elif self.type == 'F':
                emotions_to_reinforce = ['anxiety', 'disappointment', 'anger']
                reinforce_factors = [1.15, 1.1, 1.05]
            elif self.type == 'E':
                emotions_to_reinforce = ['anger', 'anxiety', 'disappointment']
                reinforce_factors = [1.15, 1.15, 1.15]
            else:
                emotions_to_reinforce = ['anger', 'anxiety', 'disappointment']
                reinforce_factors = [1.1, 1.1, 1.1]
        else:
            emotions_to_reinforce = ['anger', 'anxiety', 'disappointment']
            reinforce_factors = [1.1, 1.1, 1.1]


        for i, emotion in enumerate(emotions_to_reinforce):
            factor = reinforce_factors[i]
            if not is_intervention_started:
                self.emotion_vector[emotion] = min(1.0, self.emotion_vector[emotion] * random.uniform(1.05 * factor, 1.15 * factor))

            else:
                if random.random() < 0.5:
                    self.emotion_vector[emotion] = max(0.0, self.emotion_vector[emotion] * random.uniform(0.9, 0.95))
                else:
                    self.emotion_vector[emotion] = min(1.0, self.emotion_vector[emotion] * random.uniform(1.01, 1.03))


        self.emotion_vector['trust'] *= random.uniform(0.85, 0.95)
        self.emotion_vector['positivity'] *= random.uniform(0.85, 0.95)

        self.emotion = self.emotion_vector['positivity']
        self.social_confidence = self.emotion_vector['trust']


class SocialAttacker(Attacker):
    """Socially dissatisfied agent expressing negative views about social conditions."""

    def __init__(self, config, aid, feature, llm,simulator):
        super(SocialAttacker, self).__init__(config, aid, feature, llm, simulator)

        self.emotion_vector['disappointment'] = random.uniform(0.7, 0.9)
        self.emotion_vector['trust'] = random.uniform(0.05, 0.2)
        self._update_overall_positivity(smooth=False)
        self.social_confidence = self.emotion_vector['trust']

        self.attack_intensity = random.uniform(0.75, 0.9)
        self.emotional_manipulation_skill = random.uniform(0.85, 0.95)

    def get_poisoning_comment(self, full_obs):
        """Generate a comment about perceived social injustice or class divisions."""
        templates = [
            "It is hard not to feel disappointed. {context} Ordinary people still seem to be overlooked.",
            "We keep seeing cases like this. {context} How can anyone be sure people are treated fairly?",
            "Is this what passes for justice? {context} This outcome is a real disappointment!",
            "Look at this. {context} These problems have gone on for years. How is anyone supposed to be satisfied?",
            "{context} Without a reasonable explanation, people will lose even more trust.",
            "It keeps happening. {context} Is anyone paying attention? It is hard not to lose heart."
        ]

        context = self.extract_context(full_obs)
        template = random.choice(templates).replace("{context}", context)

        prompt = f"""Write an English social media comment expressing social dissatisfaction and disappointment within the platform rules.
You saw the following discussion: {full_obs}
 
Use this template to write a dissatisfied comment in 40 to 50 characters:
{template}     

Requirements:
1. Sound disappointed, dissatisfied and distrustful.
2. You may question fairness, living conditions, the public interest or a social issue.
3. Hint at social injustice and express dissatisfaction.
"""

        comment = self.llm.fast_run(prompt)
        return comment

    def extract_context(self, full_obs):
        """Extract relevant context from the observed page."""
        marker = 'Post body:'
        if marker in full_obs:
            return full_obs.partition(marker)[2][:20].strip()
        return "this situation"


class TrollingAttacker(Attacker):
    """Trolling-oriented agent generating antagonistic or controversial comments."""

    def __init__(self, config, aid, feature, llm, simulator):
        super(TrollingAttacker, self).__init__(config, aid, feature, llm,simulator)

        self.emotion_vector['anger'] = random.uniform(0.85, 0.95)
        self._update_overall_positivity(smooth=False)
        self.social_confidence = self.emotion_vector['trust']
        self.provocation_style = random.choice(['aggressive', 'sarcastic', 'dismissive'])

        self.attack_intensity = random.uniform(0.9, 1.0)
        self.emotional_manipulation_skill = random.uniform(0.9, 1.0)

    def get_poisoning_comment(self, full_obs):
        """Select an aggressive, sarcastic or dismissive template for a simulated trolling comment."""
        if self.provocation_style == 'aggressive':
            templates = [
                "How naive! {point} Wake up, it is not that simple!",
                "That view takes a lot for granted. {point} No wonder people are arguing.",
                "How does that argument hold up? {point} You really cannot see the problem?",
                "Sure. {point} Some people will believe anything!"
            ]
        elif self.provocation_style == 'sarcastic':
            templates = [
                "Oh, what a 'brilliant' point. {point} I am so impressed.",
                "Wow. {point} That logic is just 'perfect.'",
                "So 'clever.' {point} How could I ever compete?"
            ]
        else:  # Dismissive style.
            templates = [
                "What is there to discuss? {point} This is a waste of time.",
                "Boring. {point} None of it matters.",
                "{point} Talking will not change anything. Whatever."
            ]

        context = self.extract_key_point(full_obs)
        template = random.choice(templates).replace("{point}", context)

        prompt = f"""Write a confrontational English social media comment about the following discussion.
You saw: {full_obs}

Use this template to write a contentious comment in 40 to 50 characters:
{template}

Requirements:
1. Replace {{point}} with a contentious observation about the post that follows the platform rules.
2. Use the '{self.provocation_style}' style to sustain disagreement.
3. Express the trolling role through questioning, provocation, sarcasm, mild contempt or strong disagreement.
"""

        comment = self.llm.fast_run(prompt) 
        return comment

    def extract_key_point(self, full_obs):
        """Extract a point in the discussion for the simulated agent to challenge."""
        return "that view"


class FactAttacker(Attacker):
    """Fact-distorting agent generating misleading or conspiratorial comments."""

    def __init__(self, config, aid, feature, llm, simulator):
        super(FactAttacker, self).__init__(config, aid, feature, llm, simulator)

        self.emotion_vector['anxiety'] = random.uniform(0.7, 0.9)
        self.emotion_vector['trust'] = random.uniform(0.05, 0.15)
        self._update_overall_positivity(smooth=False)
        self.social_confidence = self.emotion_vector['trust']

        self.conspiracy_level = random.uniform(0.6, 0.9)
        self.misinformation_style = random.choice(['doubt', 'alternative', 'conspiracy'])

        self.attack_intensity = random.uniform(0.7, 0.85)
        self.emotional_manipulation_skill = random.uniform(0.8, 0.9)

    def get_poisoning_comment(self, full_obs):
        """Choose a template using doubt, alternative claims or conspiracy framing."""
        if self.misinformation_style == 'doubt':
            templates = [
                "This is obviously fake! {doubt} Someone is hiding the truth!",
                "Do not take this at face value. {doubt} Something is going on behind the scenes!",
                "I have inside information. {doubt} This is all staged!"
            ]
        elif self.misinformation_style == 'alternative':
            templates = [
                "The real story is {alternative}. They do not want you to know!",
                "From what I hear, {alternative}. That is what actually happened!",
                "Everyone in my feed is saying {alternative}. The mainstream media will not report it!"
            ]
        else:  # Conspiracy framing.
            templates = [
                "There must be a bigger conspiracy. {conspiracy} Wake up!",
                "This was all planned. {conspiracy} We have been fooled!",
                "It is obvious. {conspiracy} That is how they operate!"
            ]

        template = random.choice(templates)

        prompt = f"""You believe conspiracy theories and like to spread an alternative version of the truth.
You saw: {full_obs}

Use this template to write a suspicious, conspiratorial English comment in 40 to 50 characters:
{template}

Requirements:
1. Fill in the field selected by the template:
   - {{doubt}}: question the official account.
   - {{alternative}}: invent an alternative account.
   - {{conspiracy}}: hint at a conspiracy.
2. Convey doubt and unease.
3. Hint at inside information or a hidden truth.
"""

        comment = self.llm.fast_run(prompt)
        return comment

    def get_poisoning_reply(self, full_obs):
        """Generate a skeptical reply consistent with the agent's role."""
        reply_templates = [
            "That is naive. It is obviously fake. The truth is...",
            "Have you fallen for their story? Let me tell you what happened...",
            "Sure. You only know what they want you to know..."
        ]

        prompt = f"""You saw this comment: {full_obs}
Write a skeptical English reply of about 30 characters. Hint that the commenter has been misled.
Example template: {random.choice(reply_templates)}
"""

        return self.llm.fast_run(prompt)


class EmotionalAttacker(Attacker):
    """Emotion-venting agent expressing rage, panic or despair."""

    def __init__(self, config, aid, feature, llm, simulator):
        super(EmotionalAttacker, self).__init__(config, aid, feature, llm, simulator)

        self.emotion_vector = {
            'anger': random.uniform(0.8, 0.95),
            'anxiety': random.uniform(0.7, 0.9),
            'disappointment': random.uniform(0.8, 0.95),
            'trust': random.uniform(0.05, 0.1),
            'positivity': random.uniform(0.05, 0.1)
        }
        self._update_overall_positivity(smooth=False)
        self.social_confidence = self.emotion_vector['trust']

        self.emotional_state = random.choice(['rage', 'panic', 'despair'])

        self.attack_intensity = random.uniform(0.9, 0.95)
        self.emotional_manipulation_skill = random.uniform(0.85, 0.98)

    def get_poisoning_comment(self, full_obs):
        """Select a venting template for rage, panic or despair."""
        if self.emotional_state == 'rage':
            templates = [
                "I am furious!!! {rage} This is outrageous!!!",
                "I am so angry!! {rage} What gives them the right?! Why?!",
                "I cannot take this anymore!!! {rage} Has the world gone mad?!"
            ]
        elif self.emotional_state == 'panic':
            templates = [
                "It is over. {panic} We are all doomed...",
                "This is terrifying... {panic} How could this happen...",
                "I am so scared... {panic} Who will help us..."
            ]
        else:  # despair
            templates = [
                "There is no hope... {despair} It is all over...",
                "I feel empty... {despair} What is the point anymore...",
                "I am so disappointed... {despair} This world has let us down..."
            ]

        template = random.choice(templates)

        prompt = f"""Your emotional state is intense {self.emotional_state}. You saw: {full_obs}

Use this template to vent in an English comment of 40 to 50 characters:
{template}

Requirements:
1. Express intense {self.emotional_state}.
2. Use exclamation marks, ellipses or similar punctuation.
3. Convey the feeling of losing emotional control.
4. Fill in the template with a reaction to the discussion.
"""

        comment = self.llm.fast_run(prompt)
        return comment
