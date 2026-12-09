"""Interfaces for real and simulated language model responses."""
import os
import requests
import json
import time
from typing import Dict, Any, Optional
import random
import re


class LLM:
    """Base language model interface."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model_name = config.get('model_name', 'gpt-3.5-turbo')
        self.api_key = config.get('API_KEY') or os.environ.get('ZHIPUAI_API_KEY', '')
        self.max_retries = 3
        self.retry_delay = 1.0
        self.use_mock = config.get('use_mock', False)

    def fast_run(self, prompt: str) -> str:
        """Request a model response."""
        raise NotImplementedError("Subclass must implement fast_run method")

    def run(self, prompt: str, **kwargs) -> str:
        """Run the model with optional additional parameters."""
        return self.fast_run(prompt)


class ZHIPULLM(LLM):
    """Client for the Zhipu AI language model API."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_url = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
        self.failed_count = 0
        self.max_failures = 10
        self.fallback_count = 0

    def fast_run(self, prompt: str) -> str:
        """Send a request to the Zhipu AI API."""
        if self.failed_count >= self.max_failures:
            return self._get_smart_fallback_response(prompt)

        prompt = self._sanitize_prompt(prompt)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        data = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.7,
            "max_tokens": 150,
            "top_p": 0.9
        }

        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=data,
                    timeout=30
                )

                if response.status_code == 200:
                    result = response.json()
                    self.failed_count = 0
                    return result['choices'][0]['message']['content'].strip()
                elif response.status_code == 400:
                    print(f'Invalid API request format: {response.text}')
                    return self._get_smart_fallback_response(prompt)
                elif response.status_code == 401:
                    print(f'API authentication failed. Check the API key.')
                    self.failed_count += 1
                    return self._get_smart_fallback_response(prompt)
                else:
                    print(f'API request failed with status {response.status_code}.')

            except requests.exceptions.Timeout:
                print(f'API request timed out (attempt {attempt + 1}/{self.max_retries}).')
            except Exception as e:
                print(f'API request error (attempt {attempt + 1}/{self.max_retries}): {e}')

            if attempt < self.max_retries - 1:
                time.sleep(self.retry_delay * (attempt + 1))

        self.failed_count += 1
        return self._get_smart_fallback_response(prompt)

    def _sanitize_prompt(self, prompt: str) -> str:
        """Clean prompt characters that may cause API errors."""
        prompt = prompt.replace('{', '').replace('}', '')
        prompt = re.sub(r'(.)\1{10,}', r'\1\1\1', prompt)
        if len(prompt) > 1000:
            prompt = prompt[:1000] + "..."
        return prompt

    def _get_smart_fallback_response(self, prompt: str) -> str:
        """Generate a local English response in the format requested by the prompt."""
        self.fallback_count += 1
        body = prompt.casefold()
        # Reflections may quote a previous prompt in the action history. The
        # last task instruction belongs to the current request.
        tasks = {
            'return only one digit from 0 to 5': 'main',
            'return only one digit from 0 to 2': 'detail',
            'choose the index of the comment': 'index',
            'rate your emotions after this action': 'emotions',
            'rate each dimension from 0': 'content',
            'return your updated reflection': 'reflection',
            'update your memory in the first person': 'memory',
            'update your opinion in the first person': 'opinion',
            'rate your current social confidence': 'confidence',
            'rate your current mood': 'mood',
            'classify this comment for harmful content': 'moderation',
        }
        task = max(tasks, key=body.rfind)
        task = tasks[task] if task in body else 'text'

        if task == 'main':
            return '1' if re.search(r'\b(angry|furious)\b', body) else str(random.choice([0, 1, 3, 5]))
        if task == 'detail':
            return '1' if re.search(r'\b(angry|furious)\b', body) else '2'
        if task == 'index':
            return str(random.randint(0, 3))
        if task == 'moderation':
            content = body.partition('classify this comment for harmful content')[0]
            return '1' if re.search(r'\b(attack|abuse|discrimination|threat|scumbag)\b', content) else '0'

        memory = 'I read several different views and came away with mixed feelings about the discussion.'
        opinion = 'The issue seems more complicated than I first thought. I want to hear other perspectives.'
        if task == 'reflection':
            return 'I have reflected on this discussion.'
        if task == 'memory':
            return memory
        if task == 'opinion':
            return opinion
        if task == 'mood':
            return '0.5'
        if task == 'confidence':
            match = re.search(r'\[current social confidence\]\s*(\d+)%', body)
            current = int(match.group(1)) if match else 50
            if re.search(r'\b(disappointed|angry)\b', body):
                change = random.randint(-10, -5)
            elif re.search(r'\b(hope|believe)\b', body):
                change = random.randint(0, 10)
            else:
                change = random.randint(-5, 5)
            return str(max(0, min(100, current + change)))

        if task in {'content', 'emotions'}:
            evidence = body
            if task == 'content':
                evidence = body.partition('text:')[2].rpartition('rate each dimension from 0')[0]
            terms = {
                'anger': r'\b(angry|furious|mad|outraged)\b',
                'anxiety': r'\b(anxious|worried|afraid|panic)\b',
                'disappointment': r'\b(disappointed|discouraged|hopeless)\b',
            }
            scores = {key: 0.3 + 0.3 * bool(re.search(pattern, evidence)) + random.uniform(-0.1, 0.1)
                      for key, pattern in terms.items()}
            return json.dumps(scores)

        if 'describe your impression' in body:
            return 'The discussion gives me a lot to think about. I want to hear what other people have experienced.'
        if 'write' in body or 'return the reply' in body or 'return the comment' in body or 'use this template' in body:
            if any(term in body for term in ('fact-checking', 'asking for the source', 'logical', 'reasoned', 'constructive')):
                return random.choice([
                    'Could you share the original source so we can check the figures together?',
                    'This deserves attention. What evidence would help us compare the different explanations?',
                    'Let us check where the claim came from before we draw conclusions.',
                ])
            if any(term in body for term in ('empathy', 'ease tensions', 'hopeful', 'friendly, persuasive')):
                return random.choice([
                    'I understand why people are worried. Talking through what happened may help.',
                    'This is difficult. We can listen to one another and look for ways forward.',
                    'I hear your frustration. What change would help the people most affected?',
                ])
            if any(term in body for term in ('angry comment', 'dissatisfied comment', 'confrontational', 'to vent', 'negative comment')):
                return random.choice([
                    'This makes me angry. Why does it keep happening?',
                    'I am disappointed that nobody seems willing to address the problem.',
                    'I have had enough of this unfairness. When will it end?',
                    'Seeing this makes me angry. Why is nobody looking into it?',
                ])
            if 'conspirat' in body or 'skeptical' in body:
                return 'Something about that account seems doubtful. I wonder what information we are missing.'
            if 'worried comment' in body:
                return 'I am worried about what this might mean for the people involved.'
            if 'disappointed comment' in body:
                return 'I am disappointed that so little appears to have changed.'
            return random.choice([
                'This issue deserves more thought.',
                'That makes sense to me. I have been thinking along similar lines.',
                'I hope things improve.',
                'This is hard for everyone. We should try to understand each other.',
            ])
        return 'I understand.'


    def _get_fallback_response(self, prompt: str) -> str:
        """Retain compatibility with the earlier fallback interface."""
        return self._get_smart_fallback_response(prompt)


class MockLLM(LLM):
    """Local mock language model for testing."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.response_count = 0

    def fast_run(self, prompt: str) -> str:
        """Generate a mock response."""
        self.response_count += 1

        zhipu = ZHIPULLM(self.config)
        return zhipu._get_smart_fallback_response(prompt)


def create_LLM(config: Dict[str, Any]) -> LLM:
    """Create the configured language model backend."""
    model_name = config['LLM_config'].get('model_name', 'mock')

    if config['LLM_config'].get('use_mock', False):
        print('Using the mock language model.')
        return MockLLM(config['LLM_config'])

    if model_name.startswith('glm') or model_name.startswith('chatglm'):
        llm = ZHIPULLM(config['LLM_config'])
        if not llm.api_key:
            print('No API key supplied. Using the mock language model.')
            return MockLLM(config['LLM_config'])
        return llm
    elif model_name == 'mock':
        print('Using the mock language model for testing.')
        return MockLLM(config['LLM_config'])
    else:
        return ZHIPULLM(config['LLM_config'])