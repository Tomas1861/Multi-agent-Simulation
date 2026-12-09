"""State transitions, observation construction and prompt generation."""
import numpy as np
from typing import Dict, Any
from utils_enhanced import timestring_to_timestamp


STATE_CODE_TO_ACTION = {
    'EntryState': {
        '0': 'Enter'
    },
    'MainState': {
        '0': 'Like tweet',
        '1': 'Comment',
        '2': 'Repost',
        '3': 'More Comments',
        '4': 'Detailed Comment',
        '5': 'Leave'
    },
    'CommentState': {
        '0': 'Like comment',
        '1': 'Reply',
        '2': 'Back'
    }
}


def get_action_info(action: str, extra_response: Any, timestamp: float = None) -> Dict[str, Any]:
    """Build the record for an action."""
    import time
    return {
        'action': action,
        'extra_response': extra_response,
        'timestamp': timestamp if timestamp is not None else time.time()
    }


def get_view_info(social_media, current_state: str, comment_page: int = 0,
                  current_comment_id: int = None) -> str:
    """Construct the agent's view for the current interface state."""

    if current_state == 'EntryState':
        tweet = social_media.tweet_info
        view_info = f"""Post title: {tweet['title']}
Source: {tweet['source']}
Publication time: {tweet['publish_time']}
Introduction: {tweet['brief_intro']}
"""

    elif current_state == 'MainState':
        tweet = social_media.tweet_info
        view_info = f"""Post body: {tweet['content']}
Likes: {social_media.like_num} | Reposts: {social_media.repost_num} | Comments: {len(social_media.comment_list)}

Top comments:"""

        visible_comments = social_media.get_visible_comment_map(page=comment_page)

        for entry in visible_comments:
            comment = entry['comment']
            i = entry['display_index']
            view_info += f"\n[{i}] {comment.comment_text} (Likes: {comment.like_num})"
            if comment.reply_list:
                view_info += f" | Replies: {len(comment.reply_list)}"

    elif current_state == 'CommentState':
        comment = social_media.get_comment_by_cid(current_comment_id)
        if comment is not None:
            view_info = f"""Comment details:
{comment.comment_text}
Likes: {comment.like_num}

Replies:"""
            for i, reply in enumerate(comment.reply_list[:4]):
                view_info += f"\n[{i}] {reply}"
        else:
            view_info = "Comment unavailable"

    else:
        view_info = "Unknown state"

    return view_info


def get_sp_prompt(agent, view_info: str) -> str:
    """Build a perception prompt."""
    return f"""Respond in English as the following person:
[Profile] {agent.profile['description']}
[Memory] {agent.memory}
[Opinion] {agent.opinion}
[Current emotion] {agent.emotion}

You are browsing social media and just saw this page: {view_info}

Describe your impression and feelings in the first person, in about 40 characters:"""


def get_dp_prompt(agent, full_obs: str, impression: str, current_state: str) -> str:
    """Build the numbered action menu for the current view; the model returns one digit."""
    base_prompt = f"""Respond in English as the following person:
[Profile] {agent.profile['description']}
[Memory] {agent.memory}
[Opinion] {agent.opinion}
[Social confidence] {agent.social_confidence}
[Current emotion] {agent.emotion}

You just saw: {full_obs}
Your impression: {impression}
"""

    if current_state == 'MainState':
        action_prompt = """
Choose the action you would most like to take:
[0] Like the post
[1] Post a comment
[2] Repost the post
[3] Show more comments
[4] Open a comment in detail
[5] Leave

Return only one digit from 0 to 5.
Output format: a single digit
Example: 1"""

    elif current_state == 'CommentState':
        action_prompt = """
After reading the comment, choose an action:
[0] Like the comment
[1] Reply to the comment
[2] Return to the main page

Return only one digit from 0 to 2.
Output format: a single digit
Example: 1"""

    else:
        action_prompt = "\nChoose an action."

    return base_prompt + action_prompt


def get_comment_prompt(agent, impression: str) -> str:
    """Ask the agent to write a short English comment in their own voice."""
    return f"""Respond in English as the following person:
[Profile] {agent.profile['description']}
[Current opinion] {agent.opinion}

Your impression: {impression}

Write a comment expressing your views and feelings.
1. Stay in character.
2. Use 30 to 50 characters.
3. Write naturally.

Return the comment only:"""


def get_reply_prompt(agent, impression: str) -> str:
    """Ask for a short English reply addressing the selected comment."""
    return f"""Respond in English as the following person:
[Profile] {agent.profile['description']}
[Current opinion] {agent.opinion}

Your impression of the comment: {impression}

Write a reply to the comment.
1. Stay in character.
2. Use 20 to 40 characters.
3. Address the comment directly.

Return the reply only:"""


def get_comment_id(agent, impression: str) -> str:
    """Request the identifier of the comment to view."""
    return f"""You just saw several comments. Your impression: {impression}

Choose the index of the comment you want to open (an integer from 0 to 3).
Return only the digit:"""


def get_rp_prompt_summary(agent, impression: str, action_info: Dict) -> str:
    """Build a memory-update prompt."""
    return f"""Respond in English as the following person:
[Profile] {agent.profile['description']}
[Previous memory] {agent.memory}

Your latest impression: {impression}
Your action: {action_info}

Update your memory in the first person. Summarize this experience in about 30 characters:"""


def get_rp_prompt_opinion(agent, impression: str, action_info: Dict) -> str:
    """Build an opinion-update prompt."""
    return f"""Respond in English as the following person:
[Profile] {agent.profile['description']}
[Previous opinion] {agent.opinion}

Your latest impression: {impression}
Your action: {action_info}

Update your opinion in the first person. Explain any change in about 30 characters:"""


def get_rp_prompt_emotion(agent, impression: str, action_info: Dict) -> str:
    """Build an emotion-update prompt."""
    return f"""Respond in English as the following person:
[Profile] {agent.profile['description']}
[Current emotion] {agent.emotion}

Your latest impression: {impression}
Your action: {action_info}

Rate your current mood from 0 (very negative) to 1 (very positive). Return one decimal number:"""


def get_rp_prompt_socialconf(agent, impression: str, action_info: Dict) -> str:
    """Build a social-confidence update prompt."""
    return f"""Respond in English as the following person:
[Profile] {agent.profile['description']}
[Current social confidence] {agent.social_confidence * 100:.0f}%

Your latest impression: {impression}
Your action: {action_info}

How has this experience changed your confidence in society?
Rate your current social confidence. Return an integer from 0 to 100:"""


def time_func(x: float, alpha: float, A: float, T: float) -> float:
    """Evaluate the probability density for action timing."""
    return alpha * A * np.exp(alpha * (A * x - T)) / (1 + np.exp(alpha * (A * x - T))) ** 2
