# Reading the simulation text

MAEC-Sim models a discussion in Chinese. The post, the page shown to an agent, the prompts sent to the model and the agent’s responses are part of that experiment. This guide explains the Chinese strings an English-speaking reader will encounter when inspecting the source or a recorded interaction.

## From a post to a decision

[The observation and prompt builders](Code/mechanism.py) assemble the page the agent sees. The entry page shows the post title (推文标题), source (来源), publication time (发布时间) and introduction (简介). The main page shows the body, engagement counts and popular comments (热门评论). The detail view shows one comment and its replies (回复列表).

In the model-based decision path, the prompt asks the agent to choose one action and return only its number. The number depends on which page the agent sees.

| Page | Choices in the order shown to the model |
| --- | --- |
| Main post | 0 like the post, 1 comment, 2 repost, 3 show more comments, 4 open a comment in detail, 5 leave |
| Comment detail | 0 like the comment, 1 reply, 2 go back to the main page |

For the action that opens a comment, a separate prompt asks for a displayed index from 0 to 3. The simulator resolves that index to a stable comment ID. In the default lightweight mode, rules select the action. When the action requires a comment or reply, the model generates the text.

## What the prompts ask

| Source | English reading |
| --- | --- |
| [Ordinary-user prompts](Code/mechanism.py), `get_sp_prompt` | Play the role described by the profile, memory, opinion and emotional state. Read the displayed material and give a first-person impression in about 40 Chinese characters. |
| [Ordinary-user prompts](Code/mechanism.py), `get_comment_prompt` and `get_reply_prompt` | Express the agent’s view in a natural comment of 30–50 Chinese characters, or respond directly to the selected comment in 20–40 characters. Return the message itself. |
| [Agent reflection](Code/agent_enhanced.py), `get_combined_reflection_prompt` | Reconsider the agent’s memory, opinion, social confidence and emotions after the latest impression and action. Return a JSON object with `summary`, `opinion`, `social_confidence` and `emotion`. The new memory and opinion are each limited to 80 Chinese characters. |
| [Attacker roles](Code/attacker_enhanced.py) | The socially dissatisfied role voices disappointment about perceived unfairness. The trolling role uses an aggressive, sarcastic or dismissive tone. The fact-distorting role selects a template for doubt, an alternative claim or conspiracy framing. The venting role expresses rage, panic or despair. The example sentences are stimuli for the simulated discussion. |
| [Intervention agents](Code/intervention_agent.py), `generate_enhanced_intervention_comment` | Rumor refutation checks a claim, requests its source or examines its reasoning. Emotional soothing acknowledges feelings, shifts perspective or expresses hope. Rational guidance asks questions, analyzes the issue or proposes a solution. Each prompt asks for a Chinese reply in the selected style. |
| [Content scoring](Code/emotion_analyzer.py), `analyze_content_emotion` | Rate anger, anxiety, disappointment, positivity, overall negativity and the likelihood of misinformation on a scale from 0 to 1. Return only a JSON object with those six English keys. Misinformation likelihood is a model-assigned score. |

## Terms in the inputs and logs

| Chinese text | English meaning |
| --- | --- |
| 人物特点 / 人物记忆 / 人物观点 | Agent profile / memory / opinion |
| 社会信心 / 当前情绪 | Social confidence / current emotional state |
| 愤怒 / 焦虑 / 失望 / 信任 / 积极性 | Anger / anxiety / disappointment / trust / positivity |
| 评论 / 点赞 / 回复 | Comment / like / reply |
| 只返回JSON格式，不要其他解释 | Return JSON only, without an explanation. |
| 某地房价再创新高引发热议 | “Local housing prices reach a new high and spark debate,” built-in example post 0. |
| 教育资源分配不均问题引关注 | “Unequal distribution of educational resources attracts attention,” built-in example post 1. |

The built-in examples in [the input loader](Code/utils_enhanced.py) use generated profiles when the study inputs are unavailable. [Content processing](Code/social_media_enhanced.py) matches Chinese words, punctuation, links and mentions. [The fallback model](Code/llm.py) checks Chinese prompt phrases to choose its output format. Those strings must match the prompts and text they process. Console labels are in English; any agent name, message or model response printed alongside a label retains its experimental language.
